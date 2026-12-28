"""Refuse an engine pack that ``lilbee engine install`` refuses, with the function of the install.

Usage:
  check_pack_licences.py terms PLAN   screen the licence that each planned cell declares
  check_pack_licences.py archives DIR check and unpack each pack in DIR as the install does

The build workflow of the engine-packs repository runs this file from the lilbee tag that it builds.
PLAN is the JSON that its scripts/plan.sh prints: the cells of each engine. A cell that declares
``license`` passes when ``licence_permitted`` accepts the terms with every notice present, which
is the screen that the install runs on a pin. A cell with no ``license`` gets its terms from its
build, and the archive check reads them.

The archive check reads each ``.tar.gz`` and ``.zip`` file in DIR with a lock of the engine,
version, platform and backend that its ``pack.json`` states, and the tool and the libraries that the
shipped adapter of the engine gives. It unpacks one pack at a time into a temporary folder and
removes it before the next. It refuses a pack of an engine that lilbee ships no adapter for.

Each refusal prints one line that names the cell or the pack and the reason. The exit is 1 when
anything is refused.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from lilbee.providers.fleet.engine_archive import DAMAGED_ARCHIVE, members
from lilbee.providers.fleet.engine_store import (
    NOTICE_RULES,
    PACK_FILE,
    LicenceRefusedError,
    PinLock,
    UnsafeArchiveError,
    licence_permitted,
    unpack_pack,
)
from lilbee.providers.fleet.engines.choice import shipped_adapter
from lilbee.providers.fleet.host_caps import HostOS
from pack_manifest import ARCHIVE_SUFFIXES, PackDocument

EVERY_NOTICE = frozenset(rule.file for rule in NOTICE_RULES.values())


class PackRefusedError(Exception):
    """lilbee cannot read a file as a pack of a shipped engine."""


def refused_terms(plan: Mapping[str, list[Mapping[str, Any]]]) -> list[str]:
    """One line for each planned cell whose declared licence the install screen refuses."""
    return [
        f"{engine} cell {cell['cell']}: lilbee refuses the licence {cell['license']!r}, "
        "because a term is not on its permissive list."
        for engine, cells in plan.items()
        for cell in cells
        if "license" in cell and not licence_permitted(str(cell["license"]), EVERY_NOTICE)
    ]


def pack_document(archive: Path) -> PackDocument:
    """The ``pack.json`` of *archive*; refuses a pack that has none or a bad one."""
    for member in members(archive):
        if member.name == PACK_FILE and member.regular:
            try:
                return PackDocument.model_validate_json(member.read())
            except ValueError as exc:
                reason = " ".join(str(exc).split())
                raise PackRefusedError(f"{PACK_FILE} is not valid: {reason}") from exc
    raise PackRefusedError(f"the pack holds no {PACK_FILE}.")


def archive_lock(archive: Path) -> PinLock:
    """The lock for *archive*: what its ``pack.json`` states, and what the adapter needs."""
    pack = pack_document(archive)
    adapter = shipped_adapter(pack.engine)
    if adapter is None:
        raise PackRefusedError(f"lilbee ships no adapter for the engine {pack.engine}.")
    libraries = tuple(adapter.pack_libraries(HostOS(pack.platform.split("-")[0])))
    tool = adapter.pin_record()["tool"]
    return PinLock(pack.engine, pack.version, pack.backend, {}, (), "", tool, libraries)


def refused_archives(folder: Path) -> list[str]:
    """One line for each pack in *folder* that the install refuses; one line when it has none."""
    packs = sorted(p for p in folder.glob("*") if p.name.endswith(ARCHIVE_SUFFIXES))
    if not packs:
        return [f"{folder}: no {' or '.join(ARCHIVE_SUFFIXES)} file to check."]
    refused = []
    for pack in packs:
        try:
            with tempfile.TemporaryDirectory() as scratch:
                unpack_pack(archive_lock(pack), pack, Path(scratch) / "pack", pack.name)
        except (PackRefusedError, LicenceRefusedError, UnsafeArchiveError) as exc:
            refused.append(f"{pack.name}: {exc}")
        except (OSError, *DAMAGED_ARCHIVE) as exc:
            refused.append(f"{pack.name}: could not be checked: {exc}")
    return refused


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Refuse an engine pack that the install refuses.")
    sub = parser.add_subparsers(dest="check", required=True)
    sub.add_parser("terms", help="screen the licence of each planned cell").add_argument(
        "plan", type=Path
    )
    sub.add_parser("archives", help="check and unpack each pack as the install does").add_argument(
        "folder", type=Path
    )
    args = parser.parse_args(argv)
    if args.check == "terms":
        refused = refused_terms(json.loads(args.plan.read_text(encoding="utf-8")))
    else:
        refused = refused_archives(args.folder)
    for line in refused:
        print(f"::error::{line}", file=sys.stderr)
    if not refused:
        print(f"check_pack_licences {args.check}: lilbee accepts every pack.")
    return 1 if refused else 0


if __name__ == "__main__":
    raise SystemExit(main())
