"""Check that a Lemonade pack carries its server, its resources and each licence file, and no
FastFlowLM.

Usage:
  check_lemonade_pack.py pack <archive> <platform> <adapter.py>
  check_lemonade_pack.py expression <adapter.py>

``pack`` prints one line for each problem and exits 1, or prints ``OK``. The pack must have an
executable ``bin/lemond``, the resources folder, the libraries that the lilbee adapter requires,
only regular files and no FastFlowLM file. It must hold the licence of Lemonade and of each library
that the server links in, and ``pack.json`` must state the licence expression that the adapter pins.
The adapter file is parsed, not imported. ``pack_archive.py verify`` checks the name and the other
fields of ``pack.json``.

A Windows pack (a platform tag that starts with ``win``) holds ``bin/lemond.exe`` and no library
file.

``expression`` prints the licence expression that the adapter pins; the pack build states it in
``pack.json``.
"""

from __future__ import annotations

import ast
import re
import stat
import sys
from pathlib import Path, PurePosixPath
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pack_archive  # noqa: E402  (the sibling tool, found by the line above)

TOOL = "bin/lemond"
WINDOWS_TOOL = f"{TOOL}.exe"
RESOURCES = "bin/resources/"
RESOURCE_FILES = ("backend_versions.json", "defaults.json", "server_models.json")
NOTICES = ("LICENSE-lemonade",)
THIRD_PARTY = "licenses/THIRD-PARTY/lemonade/"
LIBRARY_LICENCES = (
    "CLI11.LICENSE",
    "brotli.LICENSE",
    "cpp-httplib.LICENSE",
    "curl.LICENSE",
    "libwebsockets.LICENSE",
    "nlohmann-json.LICENSE",
    "zstd.LICENSE",
)
LINUX_NOTICE = "licenses/THIRD-PARTY/libdrm/copyright"
LEFT_OUT = re.compile(r"(?i).*(fastflowlm|(^|[/._-])flm([/._-]|$)).*")


def _pins(adapter: Path) -> dict[str, Any]:
    """The literal values of the module-level names that the adapter pins for the pack."""
    wanted = ("_LICENCES", "_PACK_LIBRARIES")
    values = {
        node.targets[0].id: node.value
        for node in ast.parse(adapter.read_text(encoding="utf-8")).body
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)
    }
    missing = [name for name in wanted if name not in values]
    if missing:
        raise SystemExit(f"the adapter has no {', '.join(missing)}")
    return {name: ast.literal_eval(values[name]) for name in wanted}


def expression(adapter: Path) -> str:
    """The one licence expression that the adapter pins."""
    (pinned,) = _pins(adapter)["_LICENCES"]
    return str(pinned)


def _is_windows(platform: str) -> bool:
    return platform.startswith("win")


def _library_found(names: list[str], library: str) -> bool:
    pattern = re.compile(rf"(lib)?{re.escape(library)}(\.[\d.]+)?\.so(\.[\d.]+)?")
    return any(
        n.startswith("lib/") and pattern.fullmatch(PurePosixPath(n).name) for n in names
    )


def _server_problems(infos: dict[str, pack_archive.Member], windows: bool) -> list[str]:
    """The problems with the server file: absent, or not executable (no mode needed on Windows)."""
    tool = WINDOWS_TOOL if windows else TOOL
    info = infos.get(tool)
    if info is None:
        return [f"no {tool}"]
    if windows or (info.regular and info.mode & stat.S_IXUSR):
        return []
    return [f"{tool} is not an executable file"]


def _content_problems(
    infos: dict[str, pack_archive.Member], libraries: list[str], windows: bool
) -> list[str]:
    """The problems with the resources, libraries, links and left-out files of the pack."""
    names = list(infos)
    found = [
        f"no {RESOURCES}{resource}"
        for resource in RESOURCE_FILES
        if infos.get(f"{RESOURCES}{resource}") is None
    ]
    found.extend(
        f"no library file for {library!r} in lib"
        for library in libraries
        if not _library_found(names, library)
    )
    found.extend(
        f"{name} is a link or a special file: a pack member cannot be one"
        for name, info in infos.items()
        if not info.regular
    )
    found.extend(
        f"{name} is FastFlowLM: the pack ships none" for name in names if LEFT_OUT.fullmatch(name)
    )
    if windows:
        found.extend(
            f"{name} is a library: the Windows pack holds none"
            for name in names
            if "lib" in PurePosixPath(name).parts[:-1]
        )
    return found


def _notice_problems(infos: dict[str, pack_archive.Member], windows: bool) -> list[str]:
    """The licence files that the pack lacks or holds empty."""
    wanted = [f"licenses/{notice}" for notice in NOTICES]
    wanted.extend(f"{THIRD_PARTY}{name}" for name in LIBRARY_LICENCES)
    if not windows:
        wanted.append(LINUX_NOTICE)
    return [
        f"no non-empty {path}"
        for path in wanted
        if (info := infos.get(path)) is None or info.size == 0
    ]


def problems(archive: Path, platform: str, adapter: Path) -> list[str]:
    """Each way in which *archive* lacks what the pack needs."""
    pins = _pins(adapter)
    infos = pack_archive.listing(archive)
    if pack_archive.PACK_FILE not in infos:
        return [f"no {pack_archive.PACK_FILE}"]
    declared = pack_archive.read_document(archive).get("license")
    windows = _is_windows(platform)
    found: list[str] = []
    if declared != expression(adapter):
        found.append(f"the pack states the licence {declared!r}, the adapter pins another")
    found.extend(_server_problems(infos, windows))
    libraries = [] if windows else pins["_PACK_LIBRARIES"]
    found.extend(_content_problems(infos, libraries, windows))
    found.extend(_notice_problems(infos, windows))
    return found


def main(argv: list[str]) -> int:
    if len(argv) == 3 and argv[1] == "expression":
        print(expression(Path(argv[2])))
        return 0
    if len(argv) != 5 or argv[1] != "pack":
        raise SystemExit(__doc__)
    found = problems(Path(argv[2]), argv[3], Path(argv[4]))
    if found:
        print("\n".join(found), file=sys.stderr)
        return 1
    print("OK")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
