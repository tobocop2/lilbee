"""Write the pack list from the manifests of the published releases.

Usage: apply_pack_manifests.py

Rewrites engine_packs.json, the manifest rows compiled into lilbee. A release that
fails a check is skipped whole and printed as
``failed <engine>: <tag>: <cause>``, more lines of the cause indented by two spaces,
``fix <what to do>``, ``build`` when the fix asks for a new batch, and
``raw <the whole error>``. A moved cell is printed as
``changed <engine> <cell>: <file>``. A new version of a cell stands beside
the one before it. The exit code
is 1 when a release failed or the releases cannot be read.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from gen_engine_pins import Pins, pack_version, read_pins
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
    SCHEMA,
    Manifest,
    PackFile,
    archive_assets,
    digest,
    gh,
    releases,
)
from unpublished_packs import PACKS

ROOT = Path(__file__).resolve().parents[1]
FLEET = ROOT / "src" / "lilbee" / "providers" / "fleet"
# The engine id of a manifest row, to the name the engine's pins and issues use.
_ENGINE_NAMES = {engine: name for name, (engine, _) in PACKS.items()}
# A fix that holds these words gets the build steps of scripts/engine_pack_names.sh.
_NEW_BATCH = "publish a new batch as the build steps below say"
_BATCH_FIX = (
    "Raise the build number of each affected cell in engines/cells.yml, as its header says, "
    f"and {_NEW_BATCH}. Then delete the bad release of {REPOSITORY} if "
    f"src/lilbee/providers/fleet/{RECORD_FILE} holds none of its packs."
)
# For a fault that can be of the release or of lilbee.
_UNKNOWN_FIX = (
    "If the release is right, make lilbee read it in tools/pack_manifest.py. If it is wrong, "
    "raise the build number of each affected cell in engines/cells.yml, as its header says, "
    f"and {_NEW_BATCH}."
)
_NEWER_FIX = (
    "Make lilbee read format {found} in tools/pack_manifest.py. The release needs no change."
)
_OLDER_FIX = (
    f"This release is older than lilbee, which reads format {SCHEMA} only. If lilbee needs its "
    "packs, raise their build numbers in engines/cells.yml, as its header says, and "
    f"{_NEW_BATCH}. If not, "
    "keep the release, because an installed lilbee can use it, and keep this issue open. Until "
    "the release is deleted or lilbee reads format {found}, the daily job stays red, and it "
    "opens the issue again after a close."
)
# Fault types that a newer pack build than this lilbee also gives.
_UNKNOWN_TO_LILBEE = {"extra_forbidden", "literal_error"}
# What is wrong with a field, by the type of the validation error.
_PROBLEMS = {
    "missing": "the field {field} is missing",
    "extra_forbidden": "the field `{field}` is unknown to lilbee",
    "literal_error": "the field {field} has a value that lilbee does not know",
    "int_type": "the field {field} is not a whole number",
    "string_type": "the field {field} is not text",
    "list_type": "the field {field} is not a list",
    "model_type": "an entry is not an object",
    "greater_than_equal": "the field {field} must be at least {ge}",
    "greater_than": "the field {field} must be more than {gt}",
    "string_too_short": "the field {field} is empty",
    "string_pattern_mismatch": "the field {field} does not have the form that lilbee reads",
    "value_error": "{error}",
}
_OTHER_PROBLEM = "the field {field} has a value that lilbee does not accept"
_NAMED_PACKS = 3


class BatchError(Exception):
    """A release that cannot be applied: the cause, and what a person does next."""

    def __init__(self, cause: str, fix: str = _BATCH_FIX) -> None:
        super().__init__(cause)
        self.fix = fix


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
    return None if name is None else pack_version(PACKS[name][1], pins)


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


def quoted(text: str) -> str:
    """*text* as inline code, so that GitHub reads no mention or tag in it."""
    return f"`{text.replace('`', chr(39))}`"


def name_list(names: list[str]) -> str:
    """The first of *names*, and a count of the others."""
    named = ", ".join(names[:_NAMED_PACKS])
    if len(names) > _NAMED_PACKS:
        named += f" and {len(names) - _NAMED_PACKS} more"
    return named


def pack_names(files: Any) -> list[str]:
    """The pack file name of each entry of an unchecked manifest, else its position."""
    if not isinstance(files, list):  # unchecked JSON of a release asset
        return []
    names = []
    for position, entry in enumerate(files, start=1):
        url = entry.get("url") if isinstance(entry, dict) else None  # unchecked JSON
        name = file_name(url) if isinstance(url, str) else ""  # unchecked JSON
        names.append(quoted(name) if name else f"pack {position}")
    return names


def fault_line(problem: str, packs: list[str]) -> str:
    """One list item: a kind of fault, and the packs that have it."""
    if not packs:
        return f"- {problem[0].upper()}{problem[1:]}."
    if len(packs) == 1:
        return f"- In {packs[0]}, {problem}."
    return f"- In {len(packs)} packs, {problem}: {name_list(packs)}."


def faults(error: ValidationError, names: list[str], pack: str | None = None) -> str:
    """The faults of *error* in plain words, one line for each kind."""
    kinds: dict[str, list[str]] = {}
    for fault in error.errors():
        where, owner = fault["loc"], pack
        if where[:1] == ("files",) and len(where) > 1:
            owner, where = names[int(where[1])], where[2:]
        field = ".".join(str(part) for part in where).replace("`", "'")
        values = {**fault.get("ctx", {}), "field": field}
        problem = _PROBLEMS.get(fault["type"], _OTHER_PROBLEM).format(**values)
        packs = kinds.setdefault(problem, [])
        if owner is not None:
            packs.append(owner)
    head = "The manifest has this fault:" if len(kinds) == 1 else "The manifest has these faults:"
    return "\n".join([head, *(fault_line(problem, packs) for problem, packs in kinds.items())])


def fault_fix(error: ValidationError) -> str:
    """What a person does about the faults of *error*."""
    unknown = any(fault["type"] in _UNKNOWN_TO_LILBEE for fault in error.errors())
    return _UNKNOWN_FIX if unknown else _BATCH_FIX


def format_fix(found: object) -> str:
    """What a person does about a manifest that states the format *found*."""
    if type(found) is not int:  # unchecked JSON of a release asset; a bool is not a format
        return _BATCH_FIX
    return (_NEWER_FIX if found > SCHEMA else _OLDER_FIX).format(found=found)


def rejection(tag: str, text: str, error: ValidationError) -> BatchError:
    """Why lilbee does not read the manifest *text*; the format number is judged first."""
    try:
        document = json.loads(text)
    except json.JSONDecodeError as bad:
        return BatchError(f"The manifest is not JSON (line {bad.lineno}, column {bad.colno}).")
    if not isinstance(document, dict):  # unchecked JSON of a release asset
        return BatchError("The manifest is not a JSON object.")
    found = document.get("schema")
    if found == SCHEMA:
        return BatchError(faults(error, pack_names(document.get("files"))), fault_fix(error))
    if found is None:
        stated = "states no format number"
    else:
        number = str(found) if type(found) is int else quoted(json.dumps(found))
        stated = f"is in format {number}"
    return BatchError(
        f"The manifest of {quoted(tag)} {stated}, and lilbee reads format {SCHEMA}.",
        format_fix(found),
    )


def read_manifest(tag: str) -> Manifest:
    """The checked manifest of the release *tag*."""
    text = download_manifest(tag)
    try:
        return Manifest.model_validate_json(text)
    except ValidationError as error:
        raise rejection(tag, text, error) from error


def check_file(entry: PackFile, tag: str, asset: dict[str, Any]) -> None:
    """Refuse an entry that disagrees with its release asset."""
    name = file_name(entry.url)
    if (entry.sha256, entry.size) != (digest(asset), asset["size"]):
        raise BatchError(f"The sha256 or size of {quoted(name)} is not that of the release asset.")
    if entry.url != f"{PACKAGES_URL}{tag}/{name}":
        raise BatchError(f"The url of {quoted(name)} is not that of its release asset.")


def listing_fault(differences: Mapping[str, Iterable[str]]) -> str:
    """How the packs that a manifest lists differ from the packs of its release."""
    lines = [
        f"- {label}: {name_list([quoted(name) for name in sorted(names)])}."
        for label, names in differences.items()
        if names
    ]
    return "\n".join(["The manifest does not list exactly the packs of the release.", *lines])


def check_manifest(manifest: Manifest, tag: str, assets: dict[str, dict[str, Any]]) -> None:
    """Refuse a manifest that does not list exactly the packs of its release, each as it is."""
    listed = Counter(file_name(entry.url) for entry in manifest.files)
    differences = {
        "Not in the manifest": set(assets) - set(listed),
        "Not in the release": set(listed) - set(assets),
        "Listed more than once": {name for name, count in listed.items() if count > 1},
    }
    if any(differences.values()):
        raise BatchError(listing_fault(differences))
    for entry in manifest.files:
        check_file(entry, tag, assets[file_name(entry.url)])


def merge_file(records: Records, entry: PackFile) -> None:
    """Put *entry* in *records* when it is a newer build of its cell."""
    name = file_name(entry.url)
    try:
        row = PackRow(**entry.model_dump())
    except ValidationError as error:
        raise BatchError(faults(error, [], quoted(name))) from error
    slot = (row.engine, row.version, row.key)
    held = records.rows.get(slot)
    # A held row that names no archive cannot be installed, so any archive of its cell takes it.
    if held is not None and held.url.endswith(ARCHIVE_SUFFIXES):
        held_name = file_name(held.url)
        if held_name == name and held.sha256 != row.sha256:
            raise BatchError(f"The file {quoted(name)} has other bytes in another release.")
        if held.build == row.build and held_name != name:
            both = f"{quoted(name)} and {quoted(held_name)}"
            raise BatchError(f"Build {row.build} of this cell is both {both}.")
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
        raise BatchError(f"The release has no {MANIFEST}.")
    manifest = read_manifest(tag)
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


def report_failure(release: dict[str, Any], error: Exception) -> None:
    """Print the failure of *release* for each of its engines, and the whole error to the log."""
    tag = release["tag_name"]
    fix = error.fix if isinstance(error, BatchError) else _UNKNOWN_FIX  # other errors carry none
    build = "\nbuild" if _NEW_BATCH in fix else ""
    cause = "\n  ".join(" ".join(line.split()) for line in str(error).splitlines())
    raw = str(error.__cause__ or error)
    print(f"{tag}: {raw}", file=sys.stderr)
    for engine in failed_engines(release):
        print(f"failed {engine}: {tag}: {cause}\nfix {fix}{build}\nraw {' '.join(raw.split())}")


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
            report_failure(release, error)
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
