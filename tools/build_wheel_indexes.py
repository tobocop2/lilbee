#!/usr/bin/env python3
"""Build the PEP 503 indexes behind lilbee.sh with dumb-pypi.

Usage:
    build_wheel_indexes.py engines SITE [--repo OWNER/NAME]
    build_wheel_indexes.py compat SITE [--repo OWNER/NAME]

``engines`` reads the engine wheels of the latest release and writes one index for each backend
under ``SITE/<backend>/``. It fails when a backend has no wheel. ``compat`` writes the index of
the pre-Haswell lancedb wheels under ``SITE/compat/``. Each link points at a
release asset and carries the sha256 of the file. dumb-pypi is pinned in ``pyproject.toml``.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

_ENGINE_WHEEL = re.compile(r"^lilbee_engine[a-z_]*-[^-]+-1\.(?P<backend>[^-]+)-")
# dumb-pypi links every file to one prefix. The real url replaces this one per file.
_PLACEHOLDER_URL = "https://packages.invalid"
_WHEEL_ASSETS_JQ = (
    '.assets[] | select(.name | endswith(".whl")) | {name, url: .browser_download_url, digest}'
)
_COMPAT_JQ = f'.[] | select(.tag_name | test("compat")) | {_WHEEL_ASSETS_JQ}'


class Backend(StrEnum):
    """An engine backend, with one index each."""

    CPU = "cpu"
    CU124 = "cu124"
    CU125 = "cu125"
    METAL = "metal"
    ROCM = "rocm"
    VULKAN = "vulkan"


@dataclass(frozen=True)
class Wheel:
    """A wheel file name, its sha256 and the url of the release asset."""

    filename: str
    sha256: str
    url: str


def _release_wheels(path: str, jq: str) -> list[Wheel]:
    """The wheel assets that *jq* selects from the GitHub API *path*."""
    # gh is a trusted CLI on PATH and the repo in *path* is a controlled constant.
    out = subprocess.check_output(["gh", "api", "--paginate", path, "--jq", jq], text=True)
    wheels: list[Wheel] = []
    for line in out.splitlines():
        if not line.strip():
            continue
        asset = json.loads(line)
        digest = (asset.get("digest") or "").removeprefix("sha256:")
        if not digest:
            raise SystemExit(f"asset {asset['name']} has no sha256 digest from the API")
        wheels.append(Wheel(asset["name"], digest, asset["url"]))
    return wheels


def engine_wheels(repo: str) -> dict[str, list[Wheel]]:
    """The engine wheels of the latest release of *repo*, by the backend in the build tag."""
    by_backend: dict[str, list[Wheel]] = {}
    for wheel in _release_wheels(f"repos/{repo}/releases/latest", _WHEEL_ASSETS_JQ):
        if found := _ENGINE_WHEEL.match(wheel.filename):
            by_backend.setdefault(found.group("backend"), []).append(wheel)
    return by_backend


def compat_wheels(repo: str) -> list[Wheel]:
    """The wheel assets of every compat release of *repo*."""
    return _release_wheels(f"repos/{repo}/releases", _COMPAT_JQ)


def write_index(wheels: Sequence[Wheel], root: Path) -> None:
    """Write the PEP 503 index of *wheels* so that ``root`` is the index url."""
    with tempfile.TemporaryDirectory() as scratch:
        listing = Path(scratch) / "packages.json"
        lines = (json.dumps({"filename": w.filename, "hash": f"sha256={w.sha256}"}) for w in wheels)
        listing.write_text("\n".join(lines) + "\n", encoding="utf-8")
        built = Path(scratch) / "built"
        subprocess.run(
            [
                sys.executable,
                "-m",
                "dumb_pypi.main",
                "--package-list-json",
                str(listing),
                "--output-dir",
                str(built),
                "--packages-url",
                _PLACEHOLDER_URL,
                "--title",
                "lilbee wheels",
                "--no-per-release-json",
                "--no-generate-timestamp",
            ],
            check=True,
        )
        _point_links_at_assets(built / "simple", wheels)
        root.mkdir(parents=True, exist_ok=True)
        shutil.copytree(built / "simple", root, dirs_exist_ok=True)


def _point_links_at_assets(simple: Path, wheels: Sequence[Wheel]) -> None:
    pages = sorted(simple.glob("*/index.html"))
    for page in pages:
        text = page.read_text(encoding="utf-8")
        for wheel in wheels:
            text = text.replace(f"{_PLACEHOLDER_URL}/{wheel.filename}#", f"{wheel.url}#")
        page.write_text(text, encoding="utf-8")
    left = [page for page in pages if _PLACEHOLDER_URL in page.read_text(encoding="utf-8")]
    if not pages or left:
        raise SystemExit("dumb-pypi wrote a link that this tool did not point at a release asset")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    engines = commands.add_parser("engines")
    engines.add_argument("site", type=Path)
    engines.add_argument("--repo", default="tobocop2/lilbee")
    compat = commands.add_parser("compat")
    compat.add_argument("site", type=Path)
    compat.add_argument("--repo", default="tobocop2/lancedb")
    args = parser.parse_args(argv)

    if args.command == "compat":
        wheels = compat_wheels(args.repo)
        if not wheels:
            print(f"no compat wheels found in {args.repo} releases", file=sys.stderr)
            return 1
        write_index(wheels, args.site / "compat")
        print(f"compat index: {len(wheels)} wheels from {args.repo}")
        return 0

    by_backend = engine_wheels(args.repo)
    if empty := [backend for backend in Backend if backend not in by_backend]:
        missing = ", ".join(empty)
        print(
            f"the latest release of {args.repo} has no engine wheel for: {missing}",
            file=sys.stderr,
        )
        return 1
    for backend, wheels in by_backend.items():
        write_index(wheels, args.site / backend)
        print(f"backend={backend} wheels={len(wheels)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
