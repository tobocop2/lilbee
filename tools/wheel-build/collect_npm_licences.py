"""Collect the licence texts of the npm packages that a built web page carries.

Usage: collect_npm_licences.py <ui> <dist> <output> <names>

<ui> is the folder of the page's project, with node_modules installed. <dist> is its build output
with source maps. The source maps name each package whose script is in the page; the style imports
of the sources name each package whose style sheet is in it. <output> receives the licence files of
each package, and the SPDX name of each licence is appended to the file <names>. The script stops
for a package with no licence file or with a licence that is not on the permitted list. A package
whose release holds no licence file takes the text of its repository from npm-supplied/. A package
that states no licence but holds the MIT permission text counts as MIT.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
from pathlib import Path

_MODULES = "node_modules/"
_PERMITTED = frozenset(
    {"0BSD", "Apache-2.0", "BSD-2-Clause", "BSD-3-Clause", "ISC", "MIT", "OFL-1.1", "Unlicense"}
)
_STYLE_IMPORT = re.compile(
    r"""(?:@import\s+|\bimport\s+)["']([^./$"'][^"']*)["']""",
)
_TEXT_NAMES = ("license", "licence", "copying", "notice")
_SUPPLIED = Path(__file__).resolve().parent / "npm-supplied"
_MIT_GRANT = "Permission is hereby granted, free of charge"


def package_name(specifier: str) -> str:
    """The package of an import specifier: one path part, or two for a scoped package."""
    parts = specifier.split("/")
    return "/".join(parts[:2] if specifier.startswith("@") else parts[:1])


def package_folder(source: str) -> str | None:
    """The folder under node_modules of the package that holds *source*, nested ones included."""
    head, found, inside = source.partition(_MODULES)
    if not found:
        return None
    folders = inside.split(_MODULES)
    folders[-1] = package_name(folders[-1])
    return _MODULES.join(folders)


def script_packages(dist: Path) -> set[str]:
    """The package folders that the source maps of *dist* name."""
    found: set[str] = set()
    for source_map in sorted(dist.rglob("*.map")):
        sources = json.loads(source_map.read_text(encoding="utf-8"))["sources"]
        found |= {folder for source in sources if (folder := package_folder(source))}
    return found


def style_packages(source_root: Path) -> set[str]:
    """The packages whose style sheets the sources import."""
    found: set[str] = set()
    for path in sorted(source_root.rglob("*")):
        if path.suffix not in {".css", ".svelte", ".ts"}:
            continue
        for match in _STYLE_IMPORT.finditer(path.read_text(encoding="utf-8")):
            specifier = match.group(1)
            is_style = path.suffix == ".css" or specifier.endswith(".css")
            if is_style:
                found.add(package_name(specifier))
    return found


def licence_texts(folder: Path, name: str) -> list[Path]:
    """The licence files of the package in *folder*, else the supplied text of *name*."""
    held = [
        path
        for path in sorted(folder.iterdir())
        if path.is_file() and path.name.lower().startswith(_TEXT_NAMES)
    ]
    supplied = _SUPPLIED / f"{name}.txt"
    return held or ([supplied] if supplied.is_file() else [])


def collect(folder: Path, output: Path) -> str:
    """Copy the licence files of the package in *folder* to *output*; return its SPDX name."""
    meta = json.loads((folder / "package.json").read_text(encoding="utf-8"))
    label = f"{meta['name']}@{meta['version']}"
    texts = licence_texts(folder, meta["name"])
    if not texts:
        raise SystemExit(f"{label} has no licence file")
    licence = str(meta.get("license", ""))
    if not licence and any(_MIT_GRANT in path.read_text(encoding="utf-8") for path in texts):
        licence = "MIT"
    if licence not in _PERMITTED:
        raise SystemExit(f"{label} has the licence {licence!r}, which is not permitted")
    target = output / label
    target.mkdir(parents=True, exist_ok=True)
    for path in texts:
        shutil.copyfile(path, target / path.name)
    return licence


def main(argv: list[str] | None = None) -> int:
    """Collect the licences of the packages of one built page."""
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("ui", "dist", "output", "names"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args(argv)
    folders = script_packages(args.dist)
    if not folders:
        raise SystemExit(f"the source maps of {args.dist} name no package")
    folders |= style_packages(args.ui / "src")
    licences = [collect(args.ui / _MODULES / folder, args.output) for folder in sorted(folders)]
    with args.names.open("a", encoding="utf-8") as names:
        names.writelines(f"{licence}\n" for licence in licences)
    print(f"{len(licences)} npm packages")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
