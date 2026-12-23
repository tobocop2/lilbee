"""Print the manifest of one engine pack release.

Usage: write_pack_manifest.py TAG WHEEL_DIR

TAG is a release of the packs repository, a draft included. Digests and sizes come from the
release assets; the licence of each wheel comes from its METADATA in WHEEL_DIR.
"""

from __future__ import annotations

import argparse
import email
import sys
import zipfile
from pathlib import Path

from lilbee.providers.fleet.engine_record import PACKAGES_URL, wheel_cell
from pack_manifest import (
    SCHEMA,
    Manifest,
    PackFile,
    digest,
    releases,
    wheel_assets,
    wheel_parts,
)


class WriteError(Exception):
    """The release or a wheel cannot give a manifest."""


def licence_of(wheel: Path) -> str:
    """The ``License-Expression`` of the wheel's own METADATA; empty when it states none."""
    with zipfile.ZipFile(wheel) as archive:
        names = [
            n for n in archive.namelist() if n.count("/") == 1 and n.endswith(".dist-info/METADATA")
        ]
        if len(names) != 1:
            raise WriteError(f"{wheel.name}: the wheel does not have one METADATA file.")
        metadata = email.message_from_bytes(archive.read(names[0]))
    return str(metadata.get("License-Expression", ""))


def build_manifest(tag: str, folder: Path) -> Manifest:
    """The manifest of the release *tag*, with the licences of the wheels in *folder*."""
    found = [r for r in releases() if r["tag_name"] == tag]
    if not found:
        raise WriteError(f"{tag}: no such release.")
    files = []
    for name, asset in sorted(wheel_assets(found[0]).items()):
        wheel = folder / name
        if not wheel.is_file():
            raise WriteError(f"{tag}: {name} is in the release but not in {folder}.")
        version, backend, platform = wheel_parts(name)
        licence = licence_of(wheel)
        if not licence:
            raise WriteError(f"{name}: the wheel states no licence.")
        files.append(
            PackFile(
                engine=wheel_cell(name, name).engine,
                version=version,
                platform=platform,
                backend=backend,
                file=name,
                url=f"{PACKAGES_URL}{tag}/{name}",
                sha256=digest(asset),
                size=asset["size"],
                license=licence,
            )
        )
    return Manifest.model_validate({"schema": SCHEMA, "files": files})


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag")
    parser.add_argument("wheel_dir", type=Path)
    args = parser.parse_args(argv)
    try:
        manifest = build_manifest(args.tag, args.wheel_dir)
    except (WriteError, ValueError) as error:
        print(error, file=sys.stderr)
        return 1
    print(manifest.model_dump_json(by_alias=True, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
