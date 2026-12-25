"""Print the manifest of one engine pack release.

Usage: write_pack_manifest.py TAG ARCHIVE_DIR

TAG is a release of the packs repository, a draft included. Digests and sizes come from the
release assets; every other field of a row comes from the ``pack.json`` of the archive in
ARCHIVE_DIR.
"""

from __future__ import annotations

import argparse
import sys
import tarfile
import zipfile
from pathlib import Path

from lilbee.providers.fleet.engine_record import PACKAGES_URL
from pack_manifest import (
    PACK_FILE,
    SCHEMA,
    Manifest,
    PackDocument,
    PackFile,
    archive_assets,
    digest,
    releases,
)


class WriteError(Exception):
    """The release or an archive cannot give a manifest."""


def _read_member(archive: Path) -> bytes:
    """The bytes of the ``pack.json`` of *archive*."""
    if archive.suffix == ".zip":
        with zipfile.ZipFile(archive) as packed:
            return packed.read(PACK_FILE)
    with tarfile.open(archive) as tar:
        member = tar.extractfile(PACK_FILE)
        if member is None:
            raise KeyError(PACK_FILE)
        return member.read()


def pack_document(archive: Path) -> PackDocument:
    """What *archive* states about itself."""
    try:
        return PackDocument.model_validate_json(_read_member(archive))
    except (KeyError, ValueError, tarfile.TarError, zipfile.BadZipFile) as error:
        raise WriteError(f"{archive.name}: no usable {PACK_FILE}: {error}") from error


def build_manifest(tag: str, folder: Path) -> Manifest:
    """The manifest of the release *tag*, with what the archives in *folder* state."""
    found = [r for r in releases() if r["tag_name"] == tag]
    if not found:
        raise WriteError(f"{tag}: no such release.")
    files = []
    for name, asset in sorted(archive_assets(found[0]).items()):
        archive = folder / name
        if not archive.is_file():
            raise WriteError(f"{tag}: {name} is in the release but not in {folder}.")
        fields = pack_document(archive).model_dump(exclude={"schema_"})
        files.append(
            PackFile(
                **fields,
                url=f"{PACKAGES_URL}{tag}/{name}",
                sha256=digest(asset),
                size=asset["size"],
            )
        )
    if not files:
        raise WriteError(f"{tag}: the release has no engine archive.")
    return Manifest.model_validate({"schema": SCHEMA, "files": files})


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag")
    parser.add_argument("archive_dir", type=Path)
    args = parser.parse_args(argv)
    try:
        manifest = build_manifest(args.tag, args.archive_dir)
    except (WriteError, ValueError) as error:
        print(error, file=sys.stderr)
        return 1
    print(manifest.model_dump_json(by_alias=True, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
