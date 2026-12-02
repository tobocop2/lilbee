"""Check that an OpenVINO Model Server wheel carries its server, its libraries and every licence file it needs.

Usage:
  check_ovms_wheel.py wheel <wheel> <version> <build> <platform> <adapter.py>
  check_ovms_wheel.py expression <adapter.py>

``wheel`` prints one line for each problem and exits 1, or prints ``OK``. The wheel must have the name that the
version, the build and the platform give, an executable ``bin/ovms``, the libraries that the lilbee adapter requires,
no link, no speech library, and no entry for a library that the pack leaves out. It must hold the notices that the
install screen needs, by name, and a licence expression equal to the one that the adapter pins. The adapter file is
parsed, not imported.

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

PACKAGE = "lilbee_engine_ovms"
TOOL = f"{PACKAGE}/bin/ovms"
NOTICES = (
    "LICENSE-ovms",
    "NOTICE-libgit2",
    "NOTICE-ittnotify-GPL-2.0",
    "NOTICE-INTEL-IPP",
    "NOTICE-OpenSSL",
)
THIRD_PARTY = "licenses/THIRD-PARTY/ovms/"
LEFT_OUT = re.compile(r"(?i).*(espeak|ngsolve).*")


def _pins(adapter: Path) -> dict[str, Any]:
    """The literal values of the module-level names ``_VERSION``, ``_LICENCES`` and ``_PACK_LIBRARIES``."""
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


def _library_names(names: list[str], library: str) -> bool:
    pattern = re.compile(rf"(lib)?{re.escape(library)}(\.[\d.]+)?\.so(\.[\d.]+)?")
    return any(
        n.startswith(f"{PACKAGE}/lib/") and pattern.fullmatch(PurePosixPath(n).name) for n in names
    )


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
    names = list(infos)
    if pins["_VERSION"] != version:
        found.append(f"the adapter pins version {pins['_VERSION']}, the wheel has {version}")
    if declared != expression(adapter):
        found.append(f"the wheel states the licence {declared!r}, the adapter pins another")
    tool = infos.get(TOOL)
    if tool is None:
        found.append(f"no {TOOL}")
    elif not (stat.S_ISREG(tool.external_attr >> 16) and tool.external_attr >> 16 & stat.S_IXUSR):
        found.append(f"{TOOL} is not an executable file")
    found.extend(
        f"no library file for {library!r} in {PACKAGE}/lib"
        for library in pins["_PACK_LIBRARIES"]
        if not _library_names(names, library)
    )
    found.extend(
        f"{name} is a link: a wheel entry cannot be one"
        for name, info in infos.items()
        if stat.S_ISLNK(info.external_attr >> 16)
    )
    found.extend(f"{name} is left out of the pack" for name in names if LEFT_OUT.fullmatch(name))
    for notice in NOTICES:
        info = infos.get(f"{dist}/licenses/{notice}")
        if info is None or info.file_size == 0:
            found.append(f"no non-empty licenses/{notice}")
    if not any(n.startswith(f"{dist}/{THIRD_PARTY}") and infos[n].file_size for n in names):
        found.append(f"no non-empty file under {THIRD_PARTY}")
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
