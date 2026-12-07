"""Shared types and helpers for per-vendor GPU utilization backends."""

from __future__ import annotations

import logging
import re
import shutil
import subprocess
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from lilbee.providers.fleet.gpu_select import PCIVendorID
from lilbee.providers.fleet.pci import PciAddress
from lilbee.providers.fleet.proc import run_bounded
from lilbee.providers.fleet.redact import redact_output

log = logging.getLogger(__name__)

_SMI_TIMEOUT_S = 5.0
# Bounded wait for a timed-out smi tool to die before abandoning it: a driver-
# wedged sampler must not hang the util-sampling thread (it holds a lock).
_SMI_KILL_WAIT_S = 5.0
# Last non-zero outcome per call (tool and arguments, since xpu-smi runs once per device), so a
# sampler that polls every second logs a failure once.
_warned: dict[tuple[str, tuple[str, ...]], tuple[int, bool]] = {}


@dataclass(frozen=True)
class UtilSample:
    """Live utilization + temperature reading for one GPU index."""

    index: int
    utilization_pct: int | None
    temperature_c: int | None
    # VRAM: optional; populated when the backend's tool also reports memory.
    # 0 is used as sentinel (no data), not "0 bytes used".
    free_bytes: int
    total_bytes: int
    # The card's bus address when the reader printed it in the same row as the figures.
    pci: PciAddress | None = None


class UtilBackend(Protocol):
    """One vendor's live-util probe: given indices, returns per-index samples."""

    @property
    def pci_vendor(self) -> PCIVendorID | None: ...

    def sample(self, indices: frozenset[int]) -> dict[int, UtilSample]: ...


def run_tool(
    tool: str, args: Sequence[str], timeout: float, stderr_sink: list[str] | None = None
) -> tuple[str, int | None]:
    """Resolve tool via shutil.which and run it: ``(stdout, exit code)``.

    The exit code is ``None`` when the tool cannot start or hits the time limit.
    *stderr_sink* receives the tool's stderr text; see ``run_bounded``.
    """
    binary = shutil.which(tool) or tool
    try:
        return run_bounded(
            [binary, *args],
            timeout_s=timeout,
            kill_wait_s=_SMI_KILL_WAIT_S,
            label=tool,
            stderr_sink=stderr_sink,
        )
    except (OSError, subprocess.SubprocessError):
        return "", None


def run_smi(tool: str, args: Sequence[str], timeout: float = _SMI_TIMEOUT_S) -> str:
    """Resolve tool via shutil.which, run it, return what it printed.

    A tool that exits non-zero after printing rows (one device failed, the rest
    answered) keeps its rows; the parser decides whether they are usable. The
    exit code and stderr go to the log at warning, once per change of outcome.
    Returns "" when the tool is not found, prints nothing, or raises.
    """
    stderr: list[str] = []
    stdout, returncode = run_tool(tool, args, timeout, stderr)
    call = (tool, tuple(args))
    if returncode in (0, None):
        _warned.pop(call, None)
        return stdout
    outcome = (returncode, bool(stdout.strip()))
    if _warned.get(call) != outcome:
        _warned[call] = outcome
        log.warning(
            "%s exit code %d, %s; stderr: %s",
            tool,
            returncode,
            "keeping the rows it printed" if outcome[1] else "it printed no rows",
            redact_output("".join(stderr).strip()) or "(none)",
        )
    return stdout


def extract_int(obj: object, keys: tuple[str, ...]) -> int | None:
    """Return the first key's value coerced to int, or None.

    Accepts integer, float, and decimal-string values (e.g. "35.0" from rocm-smi).
    """
    if not isinstance(obj, dict):
        return None
    for key in keys:
        val = obj.get(key)
        if val is not None:
            try:
                return int(float(val))
            except (ValueError, TypeError):
                pass
    return None


def parse_device_index(key: str) -> int | None:
    """Extract a GPU index from keys like 'card0', 'GPU[0]', '0'."""
    m = re.search(r"\d+", key)
    return int(m.group()) if m else None


def _coerce_metric(val: object) -> int | None:
    """Coerce a metric value to int: a bare number, a decimal string, or {"value": N}."""
    if isinstance(val, dict):
        val = val.get("value")
    if isinstance(val, bool):
        return None
    if isinstance(val, (int, float)):
        return int(val)
    if isinstance(val, str):
        try:
            return int(float(val))
        except ValueError:
            return None
    return None


def find_metric(obj: object, keys: tuple[str, ...]) -> int | None:
    """Find the first of *keys* anywhere in a nested dict and coerce it to int.

    SMI tools nest the same reading differently across versions -- flat
    (``{"gfx_activity": 45}``), value-wrapped (``{"gfx_activity": {"value": 45}}``),
    or under a block (``{"usage": {"gfx_activity": {"value": 45}}}``). Searching by
    key at any depth reads all three without hard-coding one layout.
    """
    if not isinstance(obj, dict):
        return None
    for key in keys:
        if key in obj:
            found = _coerce_metric(obj[key])
            if found is not None:
                return found
    for val in obj.values():
        if isinstance(val, dict):
            found = find_metric(val, keys)
            if found is not None:
                return found
    return None
