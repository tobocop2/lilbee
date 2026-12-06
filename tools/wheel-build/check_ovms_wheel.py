"""Check that an OpenVINO Model Server wheel carries its server, its libraries and every licence file it needs.

Usage:
  check_ovms_wheel.py wheel <wheel> <version> <build> <platform> <adapter.py>
  check_ovms_wheel.py expression <adapter.py> [platform]

``wheel`` prints one line for each problem and exits 1, or prints ``OK``. The wheel must have the name that the
version, the build and the platform give, an executable ``bin/ovms``, the libraries that the lilbee adapter requires,
no link, no speech library, no ffmpeg file, and no entry for a library that the pack leaves out. It must hold the
notices that the install screen needs, by name, and a licence expression equal to the one that the adapter pins. The
adapter file is parsed, not imported.

A Windows wheel (a platform tag that starts with ``win``) holds ``bin/ovms.exe`` and its DLLs in ``bin/``, the notice
of the Visual C++ runtime, and the licence expression of the adapter plus the Visual C++ runtime term.

``expression`` prints the licence expression that the adapter pins; the pack build stamps it into the wheel. The
optional platform tag, when it starts with ``win``, gives the expression of the Windows wheel.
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

PACKAGE = "lilbee_engine_ovms"
TOOL = f"{PACKAGE}/bin/ovms"
WINDOWS_TOOL = f"{TOOL}.exe"
NOTICES = (
    "LICENSE-ovms",
    "NOTICE-libgit2",
    "NOTICE-ittnotify-GPL-2.0",
    "NOTICE-INTEL-IPP",
    "NOTICE-OpenSSL",
)
WINDOWS_NOTICE = "NOTICE-MICROSOFT-VC-RUNTIME"
THIRD_PARTY = "licenses/THIRD-PARTY/ovms/"
LEFT_OUT = re.compile(
    r"(?i).*(espeak|ngsolve|ffmpeg"
    r"|/(lib)?(avcodec|avformat|avutil|avdevice|avfilter|swscale|swresample|postproc)"
    r"(-\d+\.dll|\.so(\.\d+)*)).*"
)


def _pins(adapter: Path) -> dict[str, Any]:
    """The literal values of the module-level names that the adapter pins for the pack."""
    wanted = (
        "_VERSION",
        "_LICENCES",
        "_WINDOWS_TERM",
        "_PACK_LIBRARIES",
        "_WINDOWS_PACK_LIBRARIES",
    )
    values = {
        node.targets[0].id: node.value
        for node in ast.parse(adapter.read_text(encoding="utf-8")).body
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)
    }
    missing = [name for name in wanted if name not in values]
    if missing:
        raise SystemExit(f"the adapter has no {', '.join(missing)}")
    return {name: ast.literal_eval(values[name]) for name in wanted}


def _is_windows(platform: str) -> bool:
    return platform.startswith("win")


def expression(adapter: Path, platform: str = "") -> str:
    """The one licence expression that the adapter pins; a Windows wheel adds the runtime term."""
    pins = _pins(adapter)
    (pinned,) = pins["_LICENCES"]
    return f"{pinned} AND {pins['_WINDOWS_TERM']}" if _is_windows(platform) else str(pinned)


def _library_names(names: list[str], library: str, windows: bool) -> bool:
    folder, suffix = ("bin", "dll") if windows else ("lib", r"so(\.[\d.]+)?")
    pattern = re.compile(rf"(lib)?{re.escape(library)}(\.[\d.]+)?\.{suffix}")
    return any(
        n.startswith(f"{PACKAGE}/{folder}/") and pattern.fullmatch(PurePosixPath(n).name)
        for n in names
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
    infos: dict[str, zipfile.ZipInfo], library_names: list[str], windows: bool
) -> list[str]:
    """The problems with the libraries, the links and the left-out files of the wheel."""
    names = list(infos)
    folder = "bin" if windows else "lib"
    found = [
        f"no library file for {library!r} in {PACKAGE}/{folder}"
        for library in library_names
        if not _library_names(names, library, windows)
    ]
    found.extend(
        f"{name} is a link: a wheel entry cannot be one"
        for name, info in infos.items()
        if stat.S_ISLNK(info.external_attr >> 16)
    )
    found.extend(f"{name} is left out of the pack" for name in names if LEFT_OUT.fullmatch(name))
    return found


def _notice_problems(infos: dict[str, zipfile.ZipInfo], dist: str, windows: bool) -> list[str]:
    """The licence files that the wheel lacks or holds empty."""
    wanted = (*NOTICES, WINDOWS_NOTICE) if windows else NOTICES
    found = [
        f"no non-empty licenses/{notice}"
        for notice in wanted
        if (info := infos.get(f"{dist}/licenses/{notice}")) is None or info.file_size == 0
    ]
    if not any(n.startswith(f"{dist}/{THIRD_PARTY}") and infos[n].file_size for n in infos):
        found.append(f"no non-empty file under {THIRD_PARTY}")
    return found


def problems(wheel: Path, version: str, build: str, platform: str, adapter: Path) -> list[str]:
    """Each way in which *wheel* lacks what the pack needs."""
    found: list[str] = []
    want = f"lilbee_engine_ovms-{version}-{build}-py3-none-{platform}.whl"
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
    if declared != expression(adapter, platform):
        found.append(f"the wheel states the licence {declared!r}, the adapter pins another")
    found.extend(_server_problems(infos, windows))
    libraries = pins["_WINDOWS_PACK_LIBRARIES" if windows else "_PACK_LIBRARIES"]
    found.extend(_content_problems(infos, libraries, windows))
    found.extend(_notice_problems(infos, dist, windows))
    return found


def main(argv: list[str]) -> int:
    if len(argv) in (3, 4) and argv[1] == "expression":
        print(expression(Path(argv[2]), *argv[3:]))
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
