"""Find the newer pack of an installed engine build and check that a new build starts."""

from __future__ import annotations

import subprocess
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from lilbee.providers.base import ProviderError
from lilbee.providers.fleet.engine_index import (
    PUBLISHED,
    Row,
    build_number,
    compiled_rows,
    offer,
)
from lilbee.providers.fleet.engine_manifest import cell_key
from lilbee.providers.fleet.engine_record import build_manifests, wheel_cell
from lilbee.providers.fleet.engine_store import InstalledEngine, PinLock, engines_root
from lilbee.providers.fleet.engines.base import EngineAdapter
from lilbee.providers.fleet.engines.choice import pin_lock
from lilbee.providers.fleet.gpu_env import engine_environ
from lilbee.providers.fleet.host_caps import HostCaps

START_CHECK_TIMEOUT_S = 60.0
START_CHECK_FLAG = "--help"


class StartCheckError(Exception):
    """A new engine build does not start."""


def newer_pack(
    build: InstalledEngine, host: HostCaps, lilbee_version: str, rows: list[Row], known: list[Row]
) -> Row | None:
    """The row of the newest pack that beats *build*, from *rows*; ``None`` when none does.

    *known* holds every row that can name the installed digest.
    """
    cell = cell_key(host, build.backend)
    if cell is None:
        return None
    installed = (build.version, build_number(known, build.sha256))
    return offer(rows, build.engine, cell, installed, lilbee_version)


def offer_rows(url: str, models_dir: Path) -> list[Row]:
    """The rows an update may use: the compiled record, plus the published list with a *url*."""
    return PUBLISHED.effective_rows(engines_root(models_dir)) if url else compiled_rows()


def candidate_lock(pin: Mapping[str, Any], row: Row, backend: str) -> PinLock:
    """The lock of the build that *row* names, on the licences and tool of *pin*."""
    parts = wheel_cell(row["file"], row["file"])
    cells = build_manifests([row])[parts.engine][parts.version]
    return pin_lock(
        {
            **pin,
            "version": parts.version,
            "backend": backend,
            "sha256": row["sha256"],
            "platforms": dict(cells),
        }
    )


def start_check(adapter: EngineAdapter, binary: Path) -> None:
    """Load the server of a new build, then run the device probe of its adapter.

    Raises ``StartCheckError`` for a binary that does not load or an adapter probe that gets no
    answer. An adapter with no device listing has no probe, so only the load runs for it.
    """
    _load(binary, adapter.runtime_env(binary))
    try:
        probe = adapter.discover_devices(binary)
    except ProviderError as exc:
        raise StartCheckError(f"It did not start: {exc}") from exc
    if probe.has_listing and not probe.spoke_protocol:
        raise StartCheckError("It did not start: it gave no answer to the device listing.")


def _load(binary: Path, runtime_env: Mapping[str, str]) -> None:
    """Run *binary* with its help flag, so the file and its libraries load."""
    try:
        done = subprocess.run(  # noqa: S603 - argv is a binary of the new build and a literal
            [str(binary), START_CHECK_FLAG],
            env={**engine_environ(), **runtime_env},
            capture_output=True,
            timeout=START_CHECK_TIMEOUT_S,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise StartCheckError(f"It did not start: {exc}.") from exc
    if done.returncode != 0:
        raise StartCheckError(f"It did not start: it exited with code {done.returncode}.")
