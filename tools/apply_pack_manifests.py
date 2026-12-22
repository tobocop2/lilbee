"""Write the pack list and the licence record from the manifests of the published releases.

Usage: apply_pack_manifests.py

Rewrites engine_packs.json, the list lilbee reads at ``engine_index_url``, and
engine_licences.json. A release that fails a check is skipped whole and printed as
``failed <engine>: <tag>: <reason>``. A moved cell is printed as
``changed <engine> <cell>: <file>``. A new version of a cell stands beside
the one before it, for the installs that hold the older build. The exit code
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
from lilbee.providers.fleet.engine_index import public_version
from lilbee.providers.fleet.engine_record import (
    LICENCE_FILE,
    PACKAGES_URL,
    RECORD_FILE,
    PackRecordError,
    WheelCell,
    build_manifests,
    wheel_cell,
)
from pack_manifest import (
    MANIFEST,
    REPOSITORY,
    Manifest,
    PackFile,
    digest,
    gh,
    releases,
    wheel_assets,
    wheel_parts,
)
from unpublished_packs import PACKS, Pins

ROOT = Path(__file__).resolve().parents[1]
FLEET = ROOT / "src" / "lilbee" / "providers" / "fleet"
_WHEEL_PREFIX = "lilbee_engine_"
_ROW_FIELDS = ("file", "url", "sha256", "size")
# The wheel's distribution, to the name the engine's pins and issues use.
_ENGINE_NAMES = {distribution: name for name, (distribution, _) in PACKS.items()}


class BatchError(Exception):
    """A release that cannot be applied."""


@dataclass
class Records:
    """The pack rows by engine, version and cell; the licences by engine and cell."""

    rows: dict[tuple[str, str, str], dict[str, Any]]
    licences: dict[str, dict[str, str]]

    def copy(self) -> Records:
        return Records(dict(self.rows), {e: dict(c) for e, c in self.licences.items()})


def engine_name(name: str) -> str | None:
    """The pin name of the engine of the wheel *name*, or ``None`` for an unknown engine."""
    return _ENGINE_NAMES.get(name.removeprefix(_WHEEL_PREFIX).split("-")[0])


def pinned_version(name: str, pins: Pins) -> str | None:
    """The version the pins give the engine of the wheel *name*."""
    engine = engine_name(name)
    return None if engine is None else PACKS[engine][1](pins)


def read_records(folder: Path) -> Records:
    """The committed records of *folder*."""
    rows = {}
    for row in json.loads((folder / RECORD_FILE).read_text(encoding="utf-8")):
        parts = wheel_cell(row["file"], row["file"])
        rows[(parts.engine, parts.version, parts.key)] = row
    path = folder / LICENCE_FILE
    licences = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    return Records(rows, licences)


def write_records(folder: Path, records: Records) -> None:
    """Write both records of *folder* in a fixed order."""
    rows = sorted(records.rows.values(), key=lambda row: row["file"])
    build_manifests(rows)
    licences = {e: dict(sorted(c.items())) for e, c in sorted(records.licences.items())}
    for name, value in ((RECORD_FILE, rows), (LICENCE_FILE, licences)):
        (folder / name).write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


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
    """Refuse an entry that disagrees with its file name or with the release asset."""
    version, backend, platform = wheel_parts(entry.file)
    said = (entry.engine, entry.version, entry.platform, entry.backend)
    if said != (wheel_cell(entry.file, entry.file).engine, version, platform, backend):
        raise BatchError(f"{entry.file}: the manifest fields disagree with the file name.")
    if (entry.sha256, entry.size) != (digest(asset), asset["size"]):
        raise BatchError(f"{entry.file}: the sha256 or size is not the release asset's.")
    if entry.url != f"{PACKAGES_URL}{tag}/{entry.file}":
        raise BatchError(f"{entry.file}: the url is not the release asset's.")


def check_manifest(manifest: Manifest, tag: str, assets: dict[str, dict[str, Any]]) -> None:
    """Refuse a manifest that does not list exactly the wheels of its release, each as it is."""
    if sorted(entry.file for entry in manifest.files) != sorted(assets):
        raise BatchError("the manifest does not list exactly the wheels of the release.")
    for entry in manifest.files:
        check_file(entry, tag, assets[entry.file])


def merge_file(records: Records, entry: PackFile) -> None:
    """Put *entry* in *records* when it is a newer build of its cell."""
    parts = wheel_cell(entry.file, entry.file)
    slot = (parts.engine, parts.version, parts.key)
    held = records.rows.get(slot)
    if held is not None:
        build = wheel_cell(held["file"], held["file"]).build
        if held["file"] == entry.file and held["sha256"] != entry.sha256:
            raise BatchError(f"{entry.file}: the file has other bytes in another release.")
        if build == parts.build and held["file"] != entry.file:
            raise BatchError(f"{entry.file}: build {parts.build} is also {held['file']}.")
        if build > parts.build or held["file"] == entry.file:
            return
    records.rows[slot] = {f: getattr(entry, f) for f in _ROW_FIELDS}
    records.licences.setdefault(parts.engine, {})[parts.key] = entry.license
    drop_old_versions(records, parts)


def drop_old_versions(records: Records, new: WheelCell) -> None:
    """Keep the version of *new* and the newest other version of its cell."""
    cell = (new.engine, new.key)
    others = sorted(
        (slot for slot in records.rows if slot[::2] == cell and slot[1] != new.version),
        key=lambda slot: (public_version(slot[1]), records.rows[slot]["url"]),
    )
    for slot in others[:-1]:
        del records.rows[slot]


def moves_a_cell(records: Records, names: list[str], pins: Pins) -> bool:
    """Whether a wheel of *names* is a pinned version that the list does not hold yet."""
    for name in names:
        parts = wheel_cell(name, name)
        if parts.version != pinned_version(name, pins):
            continue
        held = records.rows.get((parts.engine, parts.version, parts.key))
        if held is None or wheel_cell(held["file"], held["file"]).build < parts.build:
            return True
    return False


def apply_release(records: Records, release: dict[str, Any], pins: Pins) -> Records:
    """*records* with the release applied; raises when the release fails a check."""
    tag = release["tag_name"]
    assets = wheel_assets(release)
    if all(a["name"] != MANIFEST for a in release["assets"]):
        if moves_a_cell(records, list(assets), pins):
            raise BatchError(f"the release has no {MANIFEST}.")
        return records
    manifest = Manifest.model_validate_json(download_manifest(tag))
    check_manifest(manifest, tag, assets)
    applied = records.copy()
    for entry in manifest.files:
        if entry.version != pinned_version(entry.file, pins):
            print(f"skipped {entry.file}: the pins name another version")
            continue
        merge_file(applied, entry)
    return applied


def failed_engines(release: dict[str, Any]) -> list[str]:
    """The engines to report for a failed release: of its wheels, else of its manifest."""
    names = list(wheel_assets(release))
    if not names and any(a["name"] == MANIFEST for a in release["assets"]):
        try:
            manifest = Manifest.model_validate_json(download_manifest(release["tag_name"]))
            names = [entry.file for entry in manifest.files]
        except ValueError:
            names = []
    engines = sorted({engine for name in names if (engine := engine_name(name))})
    return engines or [release["tag_name"]]


def published_releases() -> list[dict[str, Any]]:
    """The published releases that hold a pack or a manifest, oldest first."""
    found = [
        r
        for r in releases()
        if not r["draft"] and (wheel_assets(r) or any(a["name"] == MANIFEST for a in r["assets"]))
    ]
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
            print(f"changed {engine} {cell}: {row['file']}")
    return 1 if failed else 0


def main() -> int:
    try:
        return apply(FLEET, read_pins(ROOT))
    except subprocess.CalledProcessError as error:
        print(f"cannot read the releases of {REPOSITORY}: {error.stderr}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
