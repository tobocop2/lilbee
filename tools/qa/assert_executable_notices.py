#!/usr/bin/env python3
"""Fail when a bundled distribution of the built executable has no third-party notice.

Usage: assert_executable_notices.py [--without <list> --report <report>]
           <build output dir or .dist tree> [<site-packages>]

The tree is the standalone folder that Nuitka leaves beside the onefile executable. Given a build
output folder, the script reads its one ``*.dist`` child. <site-packages> defaults to the one of the
running interpreter, which is the build environment. A distribution of <site-packages> is bundled
when one of its import names is a top-level entry of the tree, or when the tree holds its dist-info.
The tree must hold ``lilbee/third_party/NOTICES.txt``, which is not empty and names each bundled
distribution as ``<name>-<version>``, and a folder of that name with one non-empty file or more.
A tree that holds ``<package>/driver``
(a bundled browser driver) must also hold ``lilbee/third_party/<package>-driver`` with one
non-empty file or more.

With ``--without <list> --report <report>`` the script also fails when the executable holds a
package that the build leaves out. <list> holds one ``<distribution> <package>`` for each line.
<report> is the compilation report of Nuitka, which names each compiled module: a compiled module
is in the binary and is not a file of the tree.
"""

from __future__ import annotations

import sys
import sysconfig
import xml.etree.ElementTree as ElementTree
from pathlib import Path

NOTICE_DIR = Path("lilbee") / "third_party"
INDEX = "NOTICES.txt"


def _import_names(dist: Path) -> set[str]:
    """The top-level import names of a distribution, from top_level.txt, else from RECORD."""
    top = dist / "top_level.txt"
    if top.is_file():
        return set(top.read_text(encoding="utf-8").split())
    record = dist / "RECORD"
    if not record.is_file():
        return set()
    lines = record.read_text(encoding="utf-8").splitlines()
    firsts = {line.split(",", 1)[0].split("/", 1)[0] for line in lines}
    firsts = {first for first in firsts if first and first != ".."}
    return {first.split(".", 1)[0] for first in firsts if not first.endswith(".dist-info")}


def bundled(tree: Path, site: Path) -> set[str]:
    """The ``<name>-<version>`` of each distribution of *site* that the tree holds."""
    names = [p.name for p in tree.iterdir()]
    entries = {name.split(".", 1)[0] for name in names if not name.endswith(".dist-info")}
    kept = {name for name in names if name.endswith(".dist-info")}
    return {
        dist.name.removesuffix(".dist-info")
        for dist in sorted(site.glob("*.dist-info"))
        if dist.name in kept or _import_names(dist) & entries
    }


def problems(tree: Path, site: Path) -> list[str]:
    """What is wrong with the notices of *tree*; empty when each bundled distribution has one."""
    base = tree / NOTICE_DIR
    index = base / INDEX
    text = index.read_text(encoding="utf-8", errors="replace") if index.is_file() else ""
    if not text.strip():
        return [f"{(NOTICE_DIR / INDEX).as_posix()} is missing or empty"]
    named = set(text.split())
    found = []
    for name in sorted(bundled(tree, site)):
        folder = base / name
        files = [p for p in folder.rglob("*") if p.is_file() and p.stat().st_size]
        if not files:
            found.append(f"{name}: no non-empty notice file under {(NOTICE_DIR / name).as_posix()}")
        if name not in named:
            found.append(f"{name}: not named in {(NOTICE_DIR / INDEX).as_posix()}")
    for driver in sorted(tree.glob("*/driver")):
        folder = base / f"{driver.parent.name}-driver"
        if not any(p.is_file() and p.stat().st_size for p in folder.rglob("*")):
            found.append(
                f"{driver.parent.name}: the driver has no notice file under "
                f"{(NOTICE_DIR / folder.name).as_posix()}"
            )
    return found


def left_out_problems(tree: Path, listed: Path, report: Path) -> list[str]:
    """The modules and files of a left-out package that the build holds."""
    lines = (line.split("#", 1)[0].split() for line in listed.read_text("utf-8").splitlines())
    packages = {words[1] for words in lines if words}
    root = ElementTree.parse(report).getroot()  # noqa: S314  the report of this build
    modules = [node.get("name", "") for node in root.findall("module")]
    if not modules:
        return [f"{report} names no module"]
    return [
        f"{module}: the executable compiles a module of a left-out package"
        for module in modules
        if module.split(".", 1)[0] in packages
    ] + [
        f"{path.name}: the built tree holds a left-out package"
        for path in sorted(tree.iterdir())
        if path.name.split(".", 1)[0] in packages
    ]


def find_tree(path: Path) -> Path:
    """*path* itself when it is a ``*.dist`` tree, else the one ``*.dist`` folder under it."""
    if path.name.endswith(".dist"):
        return path
    trees = sorted(path.glob("*.dist")) if path.is_dir() else []
    if len(trees) != 1:
        raise SystemExit(
            f"assert_executable_notices: {path} holds {len(trees)} *.dist trees, not one"
        )
    return trees[0]


def main(argv: list[str]) -> None:
    options: dict[str, Path] = {}
    while len(argv) >= 2 and argv[0] in ("--without", "--report"):
        options[argv[0]], argv = Path(argv[1]), argv[2:]
    if len(argv) not in (1, 2) or len(options) == 1:
        raise SystemExit(__doc__)
    tree = find_tree(Path(argv[0]))
    site = Path(argv[1] if len(argv) == 2 else sysconfig.get_path("purelib"))
    if not any(site.glob("*.dist-info")):
        raise SystemExit(f"assert_executable_notices: {site} holds no dist-info")
    found = problems(tree, site)
    if options:
        found += left_out_problems(tree, options["--without"], options["--report"])
    for problem in found:
        print(f"assert_executable_notices: {problem}", file=sys.stderr)
    if found:
        raise SystemExit(1)
    print(f"{len(bundled(tree, site))} bundled distributions, each with a notice")


if __name__ == "__main__":
    main(sys.argv[1:])
