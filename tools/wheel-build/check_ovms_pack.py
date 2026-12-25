"""Check that an OpenVINO Model Server pack carries its server, its libraries and each licence file.

Usage:
  check_ovms_pack.py pack <archive> <platform> <adapter.py>
  check_ovms_pack.py expression <adapter.py> [platform]

``pack`` prints one line for each problem and exits 1, or prints ``OK``. The pack must have an
executable ``bin/ovms``, the libraries that the lilbee adapter requires, only regular files, no
speech library, no ffmpeg file, and no entry for a library that the pack leaves out. It must hold
the notices that the install screen needs, by name, and ``pack.json`` must state the licence
expression that the adapter pins. The adapter file is parsed, not imported. ``pack_archive.py
verify`` checks the name and the other fields of ``pack.json``.

A Windows pack (a platform tag that starts with ``win``) holds ``bin/ovms.exe`` and its DLLs in
``bin/``, the notice of the Visual C++ runtime, and the licence expression of the adapter plus the
Visual C++ runtime term.

``expression`` prints the licence expression that the adapter pins; the pack build states it in
``pack.json``. The optional platform tag, when it starts with ``win``, gives the expression of the
Windows pack.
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

TOOL = "bin/ovms"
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
    """The one licence expression that the adapter pins; a Windows pack adds the runtime term."""
    pins = _pins(adapter)
    (pinned,) = pins["_LICENCES"]
    return f"{pinned} AND {pins['_WINDOWS_TERM']}" if _is_windows(platform) else str(pinned)


def _library_names(names: list[str], library: str, windows: bool) -> bool:
    folder, suffix = ("bin", "dll") if windows else ("lib", r"so(\.[\d.]+)?")
    pattern = re.compile(rf"(lib)?{re.escape(library)}(\.[\d.]+)?\.{suffix}")
    return any(
        n.startswith(f"{folder}/") and pattern.fullmatch(PurePosixPath(n).name)
        for n in names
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
    infos: dict[str, pack_archive.Member], library_names: list[str], windows: bool
) -> list[str]:
    """The problems with the libraries, the links and the left-out files of the pack."""
    names = list(infos)
    folder = "bin" if windows else "lib"
    found = [
        f"no library file for {library!r} in {folder}"
        for library in library_names
        if not _library_names(names, library, windows)
    ]
    found.extend(
        f"{name} is a link or a special file: a pack member cannot be one"
        for name, info in infos.items()
        if not info.regular
    )
    found.extend(f"{name} is left out of the pack" for name in names if LEFT_OUT.fullmatch(name))
    return found


def _notice_problems(infos: dict[str, pack_archive.Member], windows: bool) -> list[str]:
    """The licence files that the pack lacks or holds empty."""
    wanted = (*NOTICES, WINDOWS_NOTICE) if windows else NOTICES
    found = [
        f"no non-empty licenses/{notice}"
        for notice in wanted
        if (info := infos.get(f"licenses/{notice}")) is None or info.size == 0
    ]
    if not any(n.startswith(THIRD_PARTY) and infos[n].size for n in infos):
        found.append(f"no non-empty file under {THIRD_PARTY}")
    return found


def problems(archive: Path, platform: str, adapter: Path) -> list[str]:
    """Each way in which *archive* lacks what the pack needs."""
    pins = _pins(adapter)
    infos = pack_archive.listing(archive)
    if pack_archive.PACK_FILE not in infos:
        return [f"no {pack_archive.PACK_FILE}"]
    declared = pack_archive.read_document(archive).get("license")
    windows = _is_windows(platform)
    found: list[str] = []
    if declared != expression(adapter, platform):
        found.append(f"the pack states the licence {declared!r}, the adapter pins another")
    found.extend(_server_problems(infos, windows))
    libraries = pins["_WINDOWS_PACK_LIBRARIES" if windows else "_PACK_LIBRARIES"]
    found.extend(_content_problems(infos, libraries, windows))
    found.extend(_notice_problems(infos, windows))
    return found


def main(argv: list[str]) -> int:
    if len(argv) in (3, 4) and argv[1] == "expression":
        print(expression(Path(argv[2]), *argv[3:]))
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
