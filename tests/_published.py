"""Publish a fixture pack digest for the cell the session host runs.

The table comes out of the record loader, from manifest rows, as a release does.
"""

from __future__ import annotations

from typing import Any

import pytest

from lilbee.catalog import runnable
from lilbee.providers.fleet import engine_manifest
from lilbee.providers.fleet.engine_manifest import cell_key
from lilbee.providers.fleet.engine_record import build_manifests
from lilbee.providers.fleet.engines.base import EngineName
from lilbee.providers.fleet.engines.choice import ADAPTERS

PREFIX = "https://index.test/packs/"
NEWEST_HOST_OS = "99.0"


def pack_row(name: EngineName, version: str, key: str, min_os: str | None = None) -> dict[str, Any]:
    """The manifest row, less digest and size, of engine *name* for the cell *key*."""
    os_name, arch, backend = key.split("-", 2)
    default = "14.0" if os_name == "macos" else "2.28"
    floor = None if os_name == "windows" else min_os or default
    suffix = "zip" if os_name == "windows" else "tar.gz"
    return {
        "engine": name.value,
        "version": version,
        "build": 1,
        "platform": f"{os_name}-{arch}",
        "min_os": floor,
        "backend": backend,
        "url": f"{PREFIX}{name.value}-{version}-1-{os_name}-{arch}-{backend}.{suffix}",
        "license": "MIT",
    }


def render_table(packs: list[tuple[dict[str, Any], str, int]]) -> dict[str, Any]:
    """The table that the loader builds for *packs*, as (row, sha256, size)."""
    return dict(build_manifests([{**row, "sha256": sha, "size": size} for row, sha, size in packs]))


def publish(
    monkeypatch: pytest.MonkeyPatch,
    name: EngineName,
    sha: str,
    key: str | None = None,
    version: str | None = None,
    min_os: str | None = None,
    host_os: str = NEWEST_HOST_OS,
) -> None:
    """Make the table list *sha* for the pinned version of *name* in cell *key*.

    Without *key* the cell is the one the session host runs. The pack has the OS
    floor *min_os* and the host has the OS version *host_os*, newer than any floor
    unless a test is about the floor.
    """
    pin = ADAPTERS[name].pin_record()
    if key is None:
        key = cell_key(runnable.session_host(), pin["backend"])
    assert key is not None
    row = pack_row(name, version or pin["version"], key, min_os)
    table = render_table([(row, sha, 1)])
    monkeypatch.setattr(engine_manifest, "MANIFESTS", {**engine_manifest.MANIFESTS, **table})
    monkeypatch.setattr(engine_manifest, "host_os_version", lambda _os: host_os)
