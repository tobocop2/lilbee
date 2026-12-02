"""Live per-GPU activity stats for the placement view.

devices.py enumerates GPUs once (structural: index, name, total VRAM). This reads
the moving numbers, compute utilization and current free memory, so a client can
animate a per-card load bar.

Vendor-specific probing lives in gpu_backends/; this module groups devices by
backend, dispatches to resolve_backend(), and merges live samples into GpuStat
entries. Adding a new vendor means one file in gpu_backends/ and one registry
line; this file is not touched.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from lilbee.providers.fleet.devices import (
    AMD_BACKENDS,
    VULKAN_BACKEND,
    cuda_addresses,
    vulkan_addresses,
)
from lilbee.providers.fleet.gpu_backends import (
    IntelUtilHint,
    UtilSample,
    resolve_backend,
    util_backend_name,
)
from lilbee.providers.fleet.gpu_backends import (
    intel_util_hint as _detect_intel_util_hint,
)
from lilbee.providers.fleet.gpu_backends.amd import AmdCard, cards, match_cards, set_cards
from lilbee.providers.fleet.gpu_backends.nvidia import card_count, samples_by_address
from lilbee.providers.fleet.pci import PciAddress


class DeviceLike(Protocol):
    """Structural view of a probed GPU (FleetDevice or app-layer GpuInfo)."""

    @property
    def index(self) -> int: ...
    @property
    def backend(self) -> str: ...
    @property
    def name(self) -> str: ...
    @property
    def total_bytes(self) -> int: ...
    @property
    def free_bytes(self) -> int: ...


@dataclass(frozen=True)
class GpuStat:
    """A live snapshot of one GPU, keyed to its structural index."""

    index: int
    utilization_pct: int | None
    free_bytes: int
    total_bytes: int
    temperature_c: int | None = None
    # The bus address the live reading came from; ``None`` when no reading joined this card.
    pci: PciAddress | None = None


@dataclass(frozen=True)
class ThrottleSignal:
    """Host-wide GPU pressure; each figure is None when no device reports it."""

    load_pct: float | None
    temperature_c: float | None


def _safe_sample(
    backend_name: str,
    indices: frozenset[int],
) -> dict[int, UtilSample]:
    """Dispatch to the vendor backend; return {} on any failure."""
    backend = resolve_backend(backend_name)
    if backend is None:
        return {}
    try:
        return backend.sample(indices)
    except Exception:  # backends must never crash the sampler
        return {}


def _safe_amd_cards() -> list[AmdCard]:
    """The cards of the AMD tool with their readings; ``[]`` on any failure."""
    try:
        return cards()
    except Exception:  # backends must never crash the sampler
        return []


def _safe_samples_by_address() -> dict[PciAddress, UtilSample]:
    """The NVIDIA readings by bus address; ``{}`` on any failure."""
    try:
        return samples_by_address()
    except Exception:  # backends must never crash the sampler
        return {}


# One in-flight probe per device set, shared by every concurrent caller. The
# probe shells out to a vendor SMI tool (five-second timeout) and the Intel paths
# sleep and scan /proc on top, so N open placement views would otherwise mean N
# concurrent subprocesses every tick against the same hardware. A sample is
# reused for slightly under one tick, which is fresh enough for a live view and
# turns the per-client cost back into a per-machine one.
_SHARED_SAMPLE_TTL_S = 0.9
_shared_lock = threading.Lock()
_shared_sample: dict[tuple[int, ...], tuple[float, dict[int, GpuStat]]] = {}


def probe_gpu_stats_shared(devices: Sequence[DeviceLike]) -> dict[int, GpuStat]:
    """``probe_gpu_stats``, coalesced across concurrent callers.

    Callers arriving while a sample is fresh reuse it; the rest serialise on the
    lock so exactly one probe runs per device set per interval, rather than one
    per subscriber. Kept separate from ``probe_gpu_stats`` so one-shot callers
    still get an uncached reading.
    """
    key = tuple(sorted(d.index for d in devices))
    with _shared_lock:
        cached = _shared_sample.get(key)
        if cached is not None and time.monotonic() - cached[0] < _SHARED_SAMPLE_TTL_S:
            return cached[1]
        stats = probe_gpu_stats(devices)
        _shared_sample[key] = (time.monotonic(), stats)
        return stats


_NVIDIA_UTIL_BACKEND = "CUDA"
_ADDRESSED_BACKENDS = frozenset({_NVIDIA_UTIL_BACKEND, VULKAN_BACKEND})


def probe_gpu_stats(devices: Sequence[DeviceLike]) -> dict[int, GpuStat]:
    """Live stats keyed by device index. Empty when no devices are given.

    Any device that takes no sample keeps structural VRAM with util=None and
    temperature_c=None.
    """
    return _merged_stats(devices)


def probe_throttle_signal(devices: Sequence[DeviceLike]) -> ThrottleSignal:
    """The mean load and the maximum temperature of *devices*.

    The AMD cards are read as one set, because neither figure depends on which card a number
    names.
    """
    stats = _merged_stats(devices, whole_set=True).values()
    loads = [s.utilization_pct for s in stats if s.utilization_pct is not None]
    temps = [s.temperature_c for s in stats if s.temperature_c is not None]
    return ThrottleSignal(
        load_pct=sum(loads) / len(loads) if loads else None,
        temperature_c=float(max(temps)) if temps else None,
    )


def _merged_stats(devices: Sequence[DeviceLike], *, whole_set: bool = False) -> dict[int, GpuStat]:
    """Structural stats of *devices*, with live samples merged in.

    *whole_set* asks for the set of AMD cards, not each device's own card; see ``set_cards``.

    Groups *devices* by vendor backend and dispatches once per group. Any index the
    backend can't cover falls back to structural VRAM.
    """
    # Structural fallbacks: util=None, temp=None, VRAM from the probe.
    stats: dict[int, GpuStat] = {
        d.index: GpuStat(d.index, None, d.free_bytes, d.total_bytes) for d in devices
    }

    # Group by the util backend, not the raw inference backend: a Vulkan-exposed
    # consumer GPU routes to its vendor's util source by name.
    by_backend: dict[str, list[DeviceLike]] = {}
    for d in devices:
        by_backend.setdefault(util_backend_name(d.backend, d.name), []).append(d)

    lone = len(devices) == 1
    for backend_name, group in by_backend.items():
        live = (
            _amd_samples(group, whole_set=whole_set, lone=lone)
            if backend_name in AMD_BACKENDS
            else _live_samples(backend_name, group)
        )
        for index, sample in live.items():
            base = stats[index]
            # Keep structural VRAM when the backend returns the 0/0 sentinel
            # (amd-smi metric mode and xpu-smi stats both omit total VRAM); a
            # backend that does report memory takes precedence.
            free = sample.free_bytes if sample.free_bytes or sample.total_bytes else base.free_bytes
            total = sample.total_bytes if sample.total_bytes else base.total_bytes
            stats[index] = GpuStat(
                index=index,
                utilization_pct=sample.utilization_pct,
                free_bytes=free,
                total_bytes=total,
                temperature_c=sample.temperature_c,
                pci=sample.pci,
            )

    return {i: stats[i] for i in sorted(stats)}


def _bus_addresses(group: Sequence[DeviceLike]) -> dict[int, PciAddress]:
    """The bus address of each device in *group* that has one, keyed by the device's index.

    A CUDA device has the address of the card at its place in the visible list. A Vulkan
    device has the address of the loader adapter that carries its name, when one does.
    """
    found: dict[int, PciAddress] = {}
    cuda = {d.index for d in group if d.backend == _NVIDIA_UTIL_BACKEND}
    if cuda:
        found |= {i: a for i, a in cuda_addresses().items() if i in cuda}
    vulkan = [d for d in group if d.backend == VULKAN_BACKEND]
    if vulkan:
        by_name = vulkan_addresses()
        found |= {d.index: by_name[d.name] for d in vulkan if d.name in by_name}
    return found


def _amd_samples(
    group: Sequence[DeviceLike], *, whole_set: bool, lone: bool
) -> dict[int, UtilSample]:
    """The live sample of each AMD device in *group*, keyed by the device's index.

    A Vulkan device joins the card that prints the bus address the loader gives it, else the
    card the tool lists under its name. Any other device joins by name. A Vulkan device of AMD
    joins only when it is the one device listed, or when *whole_set* reads every card for the
    throttle.
    """
    joinable = group if whole_set or lone else [d for d in group if d.backend in AMD_BACKENDS]
    pair = set_cards if whole_set else match_cards
    addresses = _bus_addresses([d for d in joinable if d.backend == VULKAN_BACKEND])
    return {i: c.sample for i, c in pair(joinable, _safe_amd_cards(), addresses).items()}


def _live_samples(backend_name: str, group: Sequence[DeviceLike]) -> dict[int, UtilSample]:
    """The live sample of each device in *group*, keyed by the device's index.

    A CUDA or Vulkan device joins by bus address: its own address and the address printed
    in the reading's own row, so a mask, a loader order or an engine order never changes the
    answer. A device with no address reads nothing, unless it is the host's only GPU of its
    vendor and the vendor's tool printed one row, and that row read: then it reads that card.
    A device whose card printed no reading is left out and keeps its structural figures. No
    Intel reader prints an address so far, so a Vulkan device of Intel reads nothing. Other
    backends join by the engine's index until their readers print an address.
    """
    joined: dict[int, UtilSample] = {}
    addressed = [d for d in group if d.backend in _ADDRESSED_BACKENDS]
    if addressed and backend_name == _NVIDIA_UTIL_BACKEND:
        readings = _safe_samples_by_address()
        addresses = _bus_addresses(addressed)
        only_card = len(group) == 1 and card_count() == 1 and len(readings) == 1
        for d in addressed:
            address = addresses.get(d.index)
            if address is None and only_card:
                joined[d.index] = next(iter(readings.values()))
            elif address is not None and address in readings:
                joined[d.index] = readings[address]
    rest = [d for d in group if d.backend not in _ADDRESSED_BACKENDS]
    if rest:
        by_index = _safe_sample(backend_name, frozenset(d.index for d in rest))
        joined |= {d.index: by_index[d.index] for d in rest if d.index in by_index}
    return joined


def intel_util_hint(
    devices: Sequence[DeviceLike], stats: dict[int, GpuStat]
) -> IntelUtilHint | None:
    """The fix that would unblock an Intel GPU's missing util reading, else None.

    Fires only when an Intel device's util is actually missing; a surface turns
    the hint into a localized message (grant when intel_gpu_top is installed but
    blocked, install when it is absent, e.g. kernels too old for fdinfo).
    """
    for d in devices:
        # No Intel reader prints a bus address yet, so no tool can read a Vulkan device and
        # no install would help it.
        if util_backend_name(d.backend, d.name) != "SYCL" or d.backend == VULKAN_BACKEND:
            continue
        stat = stats.get(d.index)
        if stat is not None and stat.utilization_pct is None:
            return _detect_intel_util_hint()
    return None


def probe_intel_util_hint(devices: Sequence[DeviceLike]) -> IntelUtilHint | None:
    """Probe live stats and evaluate the Intel util hint in one call."""
    return intel_util_hint(devices, probe_gpu_stats(devices))
