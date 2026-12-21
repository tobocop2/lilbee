#!/usr/bin/env python3
"""Stage the dist-info folders of the build environment for collect_python_licences.py.

Usage: stage_notice_closure.py [--runtime <tool>] [--driver <package>]
           <site-packages> <stage> [<excluded name> ...]

Each ``*.dist-info`` of <site-packages> is copied to <stage>/lib/site-packages, except the packages
that the trailing names give. The build tool is such a package: it is installed beside the program
and is not bundled. The copy of the licence of the interpreter, ``LICENSE.txt``, goes to
<stage>/lib, where the collector reads it. The script first removes <stage>.

Nuitka bundles every installed package that the program imports, also through an optional import,
so the lock does not say what the executable holds. The whole environment does.

With ``--runtime <tool>`` the script also copies the notices of the runtime that the build tool links
into every program it builds, to <stage>/runtime/<tool>-runtime: the licence files of the tool's
dist-info except its own ``LICENSE.txt``, and the licence files of each inline copy that its build
recipes name with ``getInlineCopyFolderIfExists``. It stops when the tool has none of either.

With ``--driver <package>`` the script copies each licence, notice and third-party notice file under
<site-packages>/<package>/driver to <stage>/runtime/<package>-driver, with the layout of the driver
folder. A driver folder with no such file stops the script.
"""

from __future__ import annotations

import re
import shutil
import sys
import sysconfig
from pathlib import Path

INTERPRETER = "LICENSE.txt"
# The AGPL text of the compiler is not part of the code it builds; its runtime exception is.
COMPILER_LICENCE = "LICENSE.txt"
NOTICE_PREFIXES = ("LICENSE", "LICENCE", "NOTICE", "THIRDPARTYNOTICES")
INLINE_COPY = re.compile(r'getInlineCopyFolderIfExists\("(\w+)"\)')


def normal(name: str) -> str:
    """A package name in the form of PEP 503."""
    return re.sub(r"[-_.]+", "-", name).lower()


def interpreter_licence() -> Path | None:
    """The PSF licence of the running interpreter: in its standard library folder, else its prefix."""
    for folder in (Path(sysconfig.get_path("stdlib")), Path(sys.base_prefix)):
        if (folder / INTERPRETER).is_file():
            return folder / INTERPRETER
    return None


def stage_runtime(site: Path, target: Path, tool: str) -> list[str]:
    """Copy the notices of the runtime that *tool* links into each program to <target>/runtime/<tool>-runtime."""
    dists = [
        d
        for d in sorted(site.glob("*.dist-info"))
        if normal(d.name.removesuffix(".dist-info").rsplit("-", 1)[0]) == normal(tool)
    ]
    if not dists:
        return [f"{tool} has no dist-info in {site}"]
    out = target / "runtime" / f"{tool}-runtime"
    own = [
        p
        for p in sorted((dists[0] / "licenses").glob("*"))
        if p.is_file() and p.name != COMPILER_LICENCE
    ]
    build = site / tool / "build"
    named = {
        name
        for recipe in [*sorted(build.glob("*.scons")), build / "SconsCompilerSettings.py"]
        if recipe.is_file()
        for name in INLINE_COPY.findall(recipe.read_text(encoding="utf-8"))
    }
    inline = {
        name: sorted((build / "inline_copy" / name).glob("LICENSE*"))
        for name in sorted(named)
        if (build / "inline_copy" / name).is_dir()
    }
    found = [
        f"{tool}: the inline copy {name} has no licence file"
        for name, files in inline.items()
        if not files
    ]
    if not own or not inline:
        found.append(
            f"{tool}: the runtime licence or the licences of its inline copies are missing"
        )
    if not found:
        out.mkdir(parents=True)
        for path in own:
            shutil.copyfile(path, out / path.name)
        for name, files in inline.items():
            (out / "inline_copy" / name).mkdir(parents=True)
            for path in files:
                shutil.copyfile(path, out / "inline_copy" / name / path.name)
    return found


def is_notice_file(name: str) -> bool:
    """Whether a file name is a licence, a notice or a third-party notice of a bundled component."""
    upper = name.upper()
    return upper.startswith(NOTICE_PREFIXES) or upper.endswith(".LICENSE")


def stage_driver(site: Path, target: Path, package: str) -> list[str]:
    """Copy the notice files of <site>/<package>/driver to <target>/runtime/<package>-driver."""
    driver = site / package / "driver"
    files = (
        sorted(p for p in driver.rglob("*") if p.is_file() and is_notice_file(p.name))
        if driver.is_dir()
        else []
    )
    if not files:
        return [f"{package}: the driver folder {driver} holds no notice file"]
    out = target / "runtime" / f"{package}-driver"
    for path in files:
        destination = out / path.relative_to(driver)
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, destination)
    return []


def stage(
    site: Path,
    target: Path,
    excluded: list[str],
    runtime: str | None = None,
    driver: str | None = None,
) -> list[str]:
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
    found = stage_runtime(site, target, runtime) if runtime else []
    return found + (stage_driver(site, target, driver) if driver else [])


def main(argv: list[str]) -> None:
    options: dict[str, str] = {}
    while argv[:1] in (["--runtime"], ["--driver"]) and len(argv) >= 2:
        options[argv[0]], argv = argv[1], argv[2:]
    if len(argv) < 2:
        raise SystemExit(__doc__)
    problems = stage(
        Path(argv[0]),
        Path(argv[1]),
        argv[2:],
        options.get("--runtime"),
        options.get("--driver"),
    )
    for problem in problems:
        print(f"stage_notice_closure: {problem}", file=sys.stderr)
    if problems:
        raise SystemExit(1)
    print(f"staged {len(list((Path(argv[1]) / 'lib' / 'site-packages').iterdir()))} distributions")


if __name__ == "__main__":
    main(sys.argv[1:])
