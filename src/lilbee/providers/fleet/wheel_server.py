"""The rules for engine files by name; the standard library only.

``tools/qa/assert_engine_bundle.py`` loads this file to check the bundled engine wheel, and the
engine store uses its library and repeated-name rules on a pack.
"""

from __future__ import annotations

import re
import stat
import zipfile
from collections import Counter
from collections.abc import Iterable
from pathlib import PurePosixPath

_BIN_FILE = re.compile(r"[^/]+/bin/[^/]+")
_LIBRARY_SUFFIX = r"(\.[\d.]+)?\.(so|dylib|dll)(\.[\d.]+)?"


def repeated_entries(names: Iterable[str]) -> dict[str, int]:
    """Each entry name held more than once, mapped to its count, in name order."""
    return dict(sorted((n, c) for n, c in Counter(names).items() if c > 1))


def server_entry(names: list[str], tool: str) -> str | None:
    """The first ``<package>/bin/`` entry of *names* named *tool* or ``<tool>.exe``."""
    found = sorted(
        n
        for n in names
        if _BIN_FILE.fullmatch(n) and PurePosixPath(n).name in (tool, f"{tool}.exe")
    )
    return found[0] if found else None


def holds_library(names: Iterable[str], library: str) -> bool:
    """True when a file of *names* is the shared library *library*."""
    pattern = re.compile(rf"(lib)?{re.escape(library)}{_LIBRARY_SUFFIX}")
    return any(pattern.fullmatch(PurePosixPath(n).name) for n in names)


def server_problems(
    archive: zipfile.ZipFile, tool: str, libraries: Iterable[str] = ()
) -> list[str]:
    """What stops the server *tool* of *archive* from running; empty when nothing does.

    The server must be present. Every copy needs the owner execute bit unless it is an ``.exe``.
    Each of *libraries* must be a shared library somewhere in the package of the server.
    """
    names = archive.namelist()
    server = server_entry(names, tool)
    if server is None:
        return [f"has no {tool} in its bin directory"]
    problems = []
    copies = [info for info in archive.infolist() if info.filename == server]
    runs = all(info.external_attr >> 16 & stat.S_IXUSR for info in copies)
    if not server.endswith(".exe") and not runs:
        problems.append(f"holds {server!r} without the execute bit")
    package = server.split("/", 1)[0]
    inside = [n for n in names if n.startswith(f"{package}/")]
    problems.extend(
        f"has no library file for {library!r} in its {package} folder"
        for library in libraries
        if not holds_library(inside, library)
    )
    return problems
