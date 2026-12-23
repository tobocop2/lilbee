"""Write the pack list and the licence record from the manifests of the published releases.

Usage: apply_pack_manifests.py

Rewrites engine_packs.json, the manifest rows compiled into lilbee. A release that
fails a check is skipped whole and printed as
``failed <engine>: <tag>: <reason>``. A moved cell is printed as
``changed <engine> <cell>: <file>``. A new version of a cell stands beside
the one before it. The exit code
is 1 when a release failed or the releases cannot be read.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from gen_engine_pins import read_pins
from lilbee.providers.fleet.engine_record import (
    PACKAGES_URL,
    RECORD_FILE,
    PackRecordError,
    PackRow,
    build_manifests,
    parse_rows,
    public_version,
)
from pack_manifest import (
    ARCHIVE_SUFFIXES,
    MANIFEST,
    REPOSITORY,
    Manifest,
    PackFile,
    archive_assets,
    digest,
    gh,
    releases,
)
from unpublished_packs import PACKS, Pins

ROOT = Path(__file__).resolve().parents[1]
FLEET = ROOT / "src" / "lilbee" / "providers" / "fleet"
# The engine id of a manifest row, to the name the engine's pins and issues use.
_ENGINE_NAMES = {engine: name for name, (engine, _) in PACKS.items()}


class BatchError(Exception):
    """A release that cannot be applied."""


@dataclass
class Records:
    """The pack rows by engine, version and cell."""

    rows: dict[tuple[str, str, str], PackRow]


def file_name(url: str) -> str:
    """The asset name that ends *url*."""
    return url.rsplit("/", 1)[-1]


def pinned_version(engine: str, pins: Pins) -> str | None:
    """The version the pins give the engine of a manifest row."""
    name = _ENGINE_NAMES.get(engine)
    return None if name is None else PACKS[name][1](pins)


def read_records(folder: Path) -> Records:
    """The committed record of *folder*."""
    rows = parse_rows(json.loads((folder / RECORD_FILE).read_text(encoding="utf-8")))
    return Records({(row.engine, row.version, row.key): row for row in rows})


def write_records(folder: Path, records: Records) -> None:
    """Write the record of *folder*, rows sorted by file name."""
    rows = [
        row.model_dump()
        for row in sorted(records.rows.values(), key=lambda row: file_name(row.url))
    ]
    build_manifests(rows)
    (folder / RECORD_FILE).write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")


def download_manifest(tag: str) -> str:
    """The text of the manifest asset of the release *tag*."""
    with tempfile.TemporaryDirectory() as folder:
        target = Path(folder) / "manifest.json"
        gh(
            "release",
            "download",
            tag,
            "--repo",
            REPOSITORY,
            "--pattern",
            MANIFEST,
            "--output",
            str(target),
        )
        return target.read_text(encoding="utf-8")


def check_file(entry: PackFile, tag: str, asset: dict[str, Any]) -> None:
    """Refuse an entry that disagrees with its release asset."""
    name = file_name(entry.url)
    if (entry.sha256, entry.size) != (digest(asset), asset["size"]):
        raise BatchError(f"{name}: the sha256 or size is not the release asset's.")
    if entry.url != f"{PACKAGES_URL}{tag}/{name}":
        raise BatchError(f"{name}: the url is not the release asset's.")


def check_manifest(manifest: Manifest, tag: str, assets: dict[str, dict[str, Any]]) -> None:
    """Refuse a manifest that does not list exactly the packs of its release, each as it is."""
    if sorted(file_name(entry.url) for entry in manifest.files) != sorted(assets):
        raise BatchError("the manifest does not list exactly the packs of the release.")
    for entry in manifest.files:
        check_file(entry, tag, assets[file_name(entry.url)])


def merge_file(records: Records, entry: PackFile) -> None:
    """Put *entry* in *records* when it is a newer build of its cell."""
    row = PackRow(**entry.model_dump())
    slot = (row.engine, row.version, row.key)
    name = file_name(row.url)
    held = records.rows.get(slot)
    # A held row that names no archive cannot be installed, so any archive of its cell takes it.
    if held is not None and held.url.endswith(ARCHIVE_SUFFIXES):
        held_name = file_name(held.url)
        if held_name == name and held.sha256 != row.sha256:
            raise BatchError(f"{name}: the file has other bytes in another release.")
        if held.build == row.build and held_name != name:
            raise BatchError(f"{name}: build {row.build} is also {held_name}.")
        if held.build > row.build or held_name == name:
            return
    records.rows[slot] = row
    drop_old_versions(records, row)


def drop_old_versions(records: Records, new: PackRow) -> None:
    """Keep the version of *new* and the newest other version of its cell."""
    cell = (new.engine, new.key)
    others = sorted(
        (slot for slot in records.rows if slot[::2] == cell and slot[1] != new.version),
        key=lambda slot: (public_version(slot[1]), records.rows[slot].url),
    )
    for slot in others[:-1]:
        del records.rows[slot]


def apply_release(records: Records, release: dict[str, Any], pins: Pins) -> Records:
    """*records* with the release applied; raises when the release fails a check."""
    tag = release["tag_name"]
    if all(a["name"] != MANIFEST for a in release["assets"]):
        raise BatchError(f"the release has no {MANIFEST}.")
    manifest = Manifest.model_validate_json(download_manifest(tag))
    check_manifest(manifest, tag, archive_assets(release))
    applied = Records(dict(records.rows))
    for entry in manifest.files:
        if entry.version != pinned_version(entry.engine, pins):
            print(f"skipped {file_name(entry.url)}: the pins name another version")
            continue
        merge_file(applied, entry)
    return applied


def engine_of(name: str) -> str | None:
    """The pin name of the engine of the archive *name*, or ``None`` for an unknown engine."""
    return next((pin for eid, pin in _ENGINE_NAMES.items() if name.startswith(f"{eid}-")), None)


def failed_engines(release: dict[str, Any]) -> list[str]:
    """The engines to report for a failed release: of its archive names, else its tag."""
    engines = {engine for name in archive_assets(release) if (engine := engine_of(name))}
    return sorted(engines) or [release["tag_name"]]


def published_releases() -> list[dict[str, Any]]:
    """The published releases that hold a pack archive, oldest first."""
    found = [r for r in releases() if not r["draft"] and archive_assets(r)]
    return sorted(found, key=lambda r: r["published_at"])


def apply(folder: Path, pins: Pins) -> int:
    """Apply every published release to the records of *folder*; 1 when one failed."""
    before = read_records(folder)
    records = before
    failed = False
    for release in published_releases():
        try:
            records = apply_release(records, release, pins)
        except (BatchError, PackRecordError, ValueError) as error:
            failed = True
            reason = " ".join(str(error).split())
            for engine in failed_engines(release):
                print(f"failed {engine}: {release['tag_name']}: {reason}")
    write_records(folder, records)
    for (engine, version, cell), row in sorted(records.rows.items()):
        if before.rows.get((engine, version, cell)) != row:
            print(f"changed {engine} {cell}: {file_name(row.url)}")
    return 1 if failed else 0


def main() -> int:
    try:
        return apply(FLEET, read_pins(ROOT))
    except subprocess.CalledProcessError as error:
        print(f"cannot read the releases of {REPOSITORY}: {error.stderr}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
