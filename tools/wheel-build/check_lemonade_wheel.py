"""Check that a Lemonade wheel carries its server, its resources and every licence file it needs, and no FastFlowLM.

Usage:
  check_lemonade_wheel.py wheel <wheel> <version> <build> <platform> <adapter.py>
  check_lemonade_wheel.py expression <adapter.py>

``wheel`` prints one line for each problem and exits 1, or prints ``OK``. The wheel must have the name that the
version, the build and the platform give, an executable ``bin/lemond``, the resources folder, the libraries that the
lilbee adapter requires, no link, no FastFlowLM file, and a licence expression equal to the one that the adapter pins.
It must hold the licence of Lemonade and of each library that the server links in. The adapter file is parsed, not
imported.

A Windows wheel (a platform tag that starts with ``win``) holds ``bin/lemond.exe`` and no library file.

``expression`` prints the licence expression that the adapter pins; the pack build stamps it into the wheel.
"""

from __future__ import annotations

import ast
import email
import re
import stat
import sys
import zipfile
from pathlib import Path, PurePosixPath
from typing import Any

PACKAGE = "lilbee_engine_lemonade"
TOOL = f"{PACKAGE}/bin/lemond"
WINDOWS_TOOL = f"{TOOL}.exe"
RESOURCES = f"{PACKAGE}/bin/resources/"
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
    wanted = ("_VERSION", "_LICENCES", "_PACK_LIBRARIES")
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
        n.startswith(f"{PACKAGE}/lib/") and pattern.fullmatch(PurePosixPath(n).name) for n in names
    )


def _server_problems(infos: dict[str, zipfile.ZipInfo], windows: bool) -> list[str]:
    """The problems with the server file: absent, or no executable file (a Windows exe needs no mode)."""
    tool = WINDOWS_TOOL if windows else TOOL
    info = infos.get(tool)
    if info is None:
        return [f"no {tool}"]
    mode = info.external_attr >> 16
    if windows or (stat.S_ISREG(mode) and mode & stat.S_IXUSR):
        return []
    return [f"{tool} is not an executable file"]


def _content_problems(
    infos: dict[str, zipfile.ZipInfo], libraries: list[str], windows: bool
) -> list[str]:
    """The problems with the resources, the libraries, the links and the left-out files of the wheel."""
    names = list(infos)
    found = [
        f"no {RESOURCES}{resource}"
        for resource in RESOURCE_FILES
        if infos.get(f"{RESOURCES}{resource}") is None
    ]
    found.extend(
        f"no library file for {library!r} in {PACKAGE}/lib"
        for library in libraries
        if not _library_found(names, library)
    )
    found.extend(
        f"{name} is a link: a wheel entry cannot be one"
        for name, info in infos.items()
        if stat.S_ISLNK(info.external_attr >> 16)
    )
    found.extend(f"{name} is FastFlowLM: the pack ships none" for name in names if LEFT_OUT.fullmatch(name))
    if windows:
        found.extend(f"{name} is a library: the Windows pack holds none" for name in names if "/lib/" in name)
    return found


def _notice_problems(infos: dict[str, zipfile.ZipInfo], dist: str, windows: bool) -> list[str]:
    """The licence files that the wheel lacks or holds empty."""
    wanted = [f"licenses/{notice}" for notice in NOTICES]
    wanted.extend(f"{THIRD_PARTY}{name}" for name in LIBRARY_LICENCES)
    if not windows:
        wanted.append(LINUX_NOTICE)
    return [
        f"no non-empty {path}"
        for path in wanted
        if (info := infos.get(f"{dist}/{path}")) is None or info.file_size == 0
    ]


def problems(wheel: Path, version: str, build: str, platform: str, adapter: Path) -> list[str]:
    """Each way in which *wheel* lacks what the pack needs."""
    found: list[str] = []
    want = f"lilbee_engine_lemonade-{version}-{build}-py3-none-{platform}.whl"
    if wheel.name != want:
        found.append(f"wrong name {wheel.name}: expected {want}")
    pins = _pins(adapter)
    with zipfile.ZipFile(wheel) as archive:
        infos = {info.filename: info for info in archive.infolist()}
        metadata = [name for name in infos if name.endswith(".dist-info/METADATA")]
        if len(metadata) != 1:
            return [*found, f"expected one METADATA file, found {len(metadata)}"]
        dist = metadata[0].removesuffix("/METADATA")
        declared = email.message_from_bytes(archive.read(metadata[0])).get("License-Expression")
    windows = _is_windows(platform)
    if pins["_VERSION"] != version:
        found.append(f"the adapter pins version {pins['_VERSION']}, the wheel has {version}")
    if declared != expression(adapter):
        found.append(f"the wheel states the licence {declared!r}, the adapter pins another")
    found.extend(_server_problems(infos, windows))
    libraries = [] if windows else pins["_PACK_LIBRARIES"]
    found.extend(_content_problems(infos, libraries, windows))
    found.extend(_notice_problems(infos, dist, windows))
    return found


def main(argv: list[str]) -> int:
    if len(argv) == 3 and argv[1] == "expression":
        print(expression(Path(argv[2])))
        return 0
    if len(argv) != 7 or argv[1] != "wheel":
        raise SystemExit(__doc__)
    found = problems(Path(argv[2]), argv[3], argv[4], argv[5], Path(argv[6]))
    if found:
        print("\n".join(found), file=sys.stderr)
        return 1
    print("OK")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
