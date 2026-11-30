"""NVIDIA card facts and utilization via bounded nvidia-smi probes.

Every probe runs the tool in a child that ``run_bounded`` kills when it hangs, so a
wedged driver costs one bounded wait and never blocks a caller on a library call.
"""

from __future__ import annotations

import logging
import math
import re
import threading
import time
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass, replace
from enum import IntEnum
from typing import Any, NamedTuple

from lilbee.providers.fleet.devices import MIB
from lilbee.providers.fleet.gpu_backends.base import UtilSample, run_tool
from lilbee.providers.fleet.gpu_select import PCIVendorID
from lilbee.providers.fleet.pci import PciAddress

log = logging.getLogger(__name__)

_TOOL = "nvidia-smi"
# The bus id is a column of the same row as the figures, so a reading names its own card.
_QUERY = "index,utilization.gpu,temperature.gpu,memory.used,memory.total,pci.bus_id"
_FIELDS = 6
# The query and the parser both read this tuple. The name is the last column: it is the only
# field that can hold a comma, and the row splits at the commas before it only.
_CARD_COLUMNS = ("index", "uuid", "pci.bus_id", "memory.total", "memory.free", "name")
_CARD_QUERY = ",".join(_CARD_COLUMNS)
_COMPUTE_QUERY = "index,compute_cap"
_COMPUTE_FIELDS = 2
_TIMEOUT_S = 5.0
# Coalesce concurrent streams: cache one probe just under the SSE tick interval.
_CACHE_TTL_S = 0.9
# A probe that timed out means the driver is wedged: callers must not each pay the wait again.
_WEDGED_TTL_S = 30.0
_CSV = "--format=csv,noheader,nounits"
_STATS_ARGS = (f"--query-gpu={_QUERY}", _CSV)
_CARD_ARGS = (f"--query-gpu={_CARD_QUERY}", _CSV)
_COMPUTE_ARGS = (f"--query-gpu={_COMPUTE_QUERY}", _CSV)
_CUDA_ARGS = ("-q", "-x")
_CUDA_VERSION = re.compile(r"<cuda_version>\s*(\d+)\.(\d+)\s*</cuda_version>")
# CUDA 12.4 is 12040: the encoding the host answer reads its driver CUDA version in.
CUDA_MAJOR_UNIT = 1000
CUDA_MINOR_UNIT = 10
_NA = "[N/A]"


class _SmiExit(IntEnum):
    """The nvidia-smi exit codes that say the host has no usable driver or no card."""

    NO_DEVICES = 6
    DRIVER_NOT_LOADED = 9
    LIBRARY_NOT_FOUND = 12


# A tool that cannot start has no exit code; it reads as no driver, as these exits do.
_NO_DRIVER_EXITS = frozenset({None, *_SmiExit})


class _CardStateExit(IntEnum):
    """The exit codes that report a card in a bad state while the rows it printed still stand."""

    POWER_CABLE = 8
    KERNEL_INTERRUPT = 10
    INFOROM_CORRUPTED = 14
    INTERNAL_ERROR = 255


_CARD_STATE_EXITS = frozenset(_CardStateExit)


class Reading(NamedTuple):
    """What one probe printed (rows only after a non-zero exit), its time limit and exit code."""

    out: str
    timed_out: bool
    returncode: int | None


class _Probe:
    """One nvidia-smi query whose answer is shared by every caller within its TTL.

    Not a ``cachetools.TTLCache``: this holds the lock *across* the probe so
    concurrent callers share one result. ``@cached(cache, lock=...)`` releases
    the lock around the call, so three concurrent misses spawn three
    subprocesses (measured). ``test_concurrent_threads_probe_once`` pins it.
    """

    def __init__(self, args: Sequence[str], ttl_s: float, row_fields: int | None = None) -> None:
        self._args = list(args)
        self._ttl_s = ttl_s
        self._row_fields = row_fields
        self._warned_code: int | None = None
        self._lock = threading.Lock()
        self._at = 0.0
        self._reading = Reading("", False, None)
        self._primed = False

    def read(self) -> Reading:
        with self._lock:
            if self._primed and time.monotonic() - self._at < self._ttl():
                return self._reading
            started = time.monotonic()
            printed, code = run_tool(_TOOL, self._args, _TIMEOUT_S)
            out = printed if code == 0 else self._rows_of_failed_run(printed, code)
            # No exit code at the limit; a tool that fails at once returns quickly.
            timed_out = code is None and time.monotonic() - started >= _TIMEOUT_S
            self._reading = Reading(out, timed_out, code)
            # Stamp after the probe: a probe that takes seconds must not age its own entry.
            self._at = time.monotonic()
            self._primed = True
            return self._reading

    def _rows_of_failed_run(self, printed: str, code: int | None) -> str:
        """The rows a card-state exit printed when every line is a row with no gap, else ``""``.

        A line that is not a row, such as an error line, takes a position and hides a lost card.
        A gap in the printed indices is a card the driver lost: a child numbers the cards it can
        still see from 0, so a kept row after the gap would name the wrong card. Warns of the exit.
        """
        if code not in _CARD_STATE_EXITS or self._row_fields is None:
            return ""
        numbered = list(_numbered(printed, self._row_fields))
        if not numbered or any(parts is None for _, parts in numbered):
            return ""
        if any(index != position for position, (index, _) in enumerate(numbered)):
            return ""
        if code != self._warned_code:
            log.warning(
                "nvidia-smi exit code %d after it printed card rows; keeping the rows", code
            )
            self._warned_code = code
        return printed

    def _ttl(self) -> float:
        """How long the last reading stays valid; only an exit 0 answer lives for the full TTL."""
        if self._reading.timed_out:
            return _WEDGED_TTL_S
        answered = bool(self._reading.out) and self._reading.returncode == 0
        return self._ttl_s if answered else min(self._ttl_s, _CACHE_TTL_S)

    def reset(self) -> None:
        with self._lock:
            self._primed = False
            self._warned_code = None
            self._reading = Reading("", False, None)


class SmiCache:
    """Utilization and card count from one shared nvidia-smi probe, parsed once per probe."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._probe = _Probe(_STATS_ARGS, _CACHE_TTL_S, _FIELDS)
        self._parsed_from: Reading | None = None
        self._value: dict[int, UtilSample] = {}
        self._cards = 0

    def stats(self) -> dict[int, UtilSample]:
        with self._lock:
            self._refresh()
            return self._value

    def cards(self) -> int:
        """Rows with an index in the last probe, whether or not their memory read."""
        with self._lock:
            self._refresh()
            return self._cards

    def _refresh(self) -> None:
        reading = self._probe.read()
        if reading is self._parsed_from:
            return
        self._value = _parse_smi_output(reading.out)
        self._cards = sum(1 for _ in _rows(reading.out, _FIELDS))
        self._parsed_from = reading

    def reset(self) -> None:
        with self._lock:
            self._probe.reset()
            self._parsed_from = None


class _KeyedMemo:
    """The last complete address map built for a key; a new key builds again.

    A map is kept only when the key and the map are not empty and, with no mask, the map names
    every address of the key.
    A failed or short card query is built again on the next call. A card whose memory prints
    unread in the card query alone is left out of the map, so with no mask the map stays
    incomplete and the card query repeats each tick until that card reads. Under a mask the
    map is kept once it is not empty, and such a card stays out until the card list or the
    mask changes.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._held: tuple[object, dict[int, PciAddress]] | None = None

    def get(
        self,
        key: tuple[frozenset[PciAddress], str | None],
        build: Callable[[], dict[int, PciAddress]],
    ) -> dict[int, PciAddress]:
        with self._lock:
            if self._held is not None and self._held[0] == key:
                return self._held[1]
            built = build()
            covers = key[1] is not None or key[0] <= set(built.values())
            complete = bool(key[0]) and bool(built) and covers
            self._held = (key, built) if complete else None
            return built

    def reset(self) -> None:
        with self._lock:
            self._held = None


_cache = SmiCache()
# The address map of the cards a child sees, built from the card query when the card list changes.
address_map = _KeyedMemo()
_cards_probe = _Probe(_CARD_ARGS, _CACHE_TTL_S, len(_CARD_COLUMNS))
# The compute capability and the driver CUDA version do not change while the process runs;
# an answer stays for the process and a failure is read again.
_compute_probe = _Probe(_COMPUTE_ARGS, math.inf)
_cuda_probe = _Probe(_CUDA_ARGS, math.inf)


@dataclass(frozen=True)
class NvidiaCard:
    """One NVIDIA card as nvidia-smi reports its memory now."""

    index: int
    uuid: str
    name: str
    total_bytes: int
    free_bytes: int
    pci: PciAddress | None = None


@dataclass(frozen=True)
class CardTotal:
    """A card's printed index, uuid and bus address, and its total bytes (``None`` if unread)."""

    index: int
    uuid: str
    total_bytes: int | None
    pci: PciAddress | None = None


@dataclass(frozen=True)
class _Listed:
    """One row of the card query; a memory figure is ``None`` when nvidia-smi prints [N/A]."""

    index: int
    uuid: str
    name: str
    total_mib: int | None
    free_mib: int | None
    pci: PciAddress | None

    def card(self) -> NvidiaCard | None:
        if self.total_mib is None or self.free_mib is None or _NA in (self.uuid, self.name):
            return None
        return NvidiaCard(
            self.index, self.uuid, self.name, self.total_mib * MIB, self.free_mib * MIB, self.pci
        )


class NvidiaBackend:
    """CUDA util backend: nvidia-smi with TTL caching."""

    pci_vendor = PCIVendorID.NVIDIA

    def sample(self, indices: frozenset[int]) -> dict[int, UtilSample]:
        return {i: s for i, s in _cache.stats().items() if i in indices}


def samples_by_address() -> dict[PciAddress, UtilSample]:
    """Each reading the shared probe printed with a bus address, keyed by that address."""
    return {s.pci: s for s in _cache.stats().values() if s.pci is not None}


def card_count() -> int:
    """Cards the driver shows, from the cached nvidia-smi probe; 0 when it cannot run."""
    return _cache.cards()


def cards() -> list[NvidiaCard]:
    """Each card in driver order; empty when nvidia-smi cannot run or any card does not read.

    A row that does not parse, or a card whose uuid, name or memory prints [N/A], is not
    dropped: dropping it would renumber the cards after it, so the whole answer is unknown.
    """
    listed = _listed(_cards_probe.read().out)
    found = [row.card() for row in listed if row is not None]
    readable = [card for card in found if card is not None]
    return readable if len(readable) == len(listed) else []


def readable_cards() -> list[NvidiaCard]:
    """Each card that reads, in driver order; a card that does not read is left out alone.

    The printed index of every other card stands, so this list names each of them correctly.
    Use ``cards`` when the whole host must be known.
    """
    return [card for row in _listed(_cards_probe.read().out) if (card := _card_of(row))]


def _card_of(row: _Listed | None) -> NvidiaCard | None:
    return None if row is None else row.card()


def card_rows() -> int:
    """Rows the driver prints, one per card even when it does not parse; 0 when it cannot run."""
    return len(_listed(_cards_probe.read().out))


def card_totals() -> list[CardTotal]:
    """Each row by printed index; a total that does not read is ``None``.

    A row that does not parse takes its position as index and has no uuid or total.
    """
    listed = _listed(_cards_probe.read().out)
    return [
        CardTotal(position, "", None)
        if row is None
        else CardTotal(
            row.index,
            row.uuid,
            None if row.total_mib is None else row.total_mib * MIB,
            row.pci,
        )
        for position, row in enumerate(listed)
    ]


def host_facts() -> dict[str, Any] | None:
    """The driver CUDA version and each card's compute capability, or ``None`` with no driver.

    ``None`` means nvidia-smi is absent or exits with a code that names no driver or no
    card. Any other failure gives every field ``None``: the driver is there and its state
    is unknown. ``gpus`` is ``None`` when a card row does not read. The ``cuda_driver``
    field is the CUDA version as ``major * 1000 + minor * 10``.
    """
    reading = _cards_probe.read()
    if reading.returncode != 0:
        return _failed_facts(reading)
    listed = _listed(reading.out)
    named = [row for row in listed if row is not None and row.name != _NA]
    caps = _compute_caps(_compute_probe.read().out) if named else {}
    gpus = [{"name": row.name, "cc": caps[row.index]} for row in named if row.index in caps]
    return {
        "cuda_driver": _cuda_code(_cuda_probe.read().out),
        "gpus": gpus if len(gpus) == len(listed) else None,
    }


def _failed_facts(reading: Reading) -> dict[str, Any] | None:
    """The host facts of a card probe that did not exit 0."""
    if not reading.timed_out and reading.returncode in _NO_DRIVER_EXITS:
        return None
    return {"cuda_driver": None, "gpus": None}


def _cuda_code(xml: str) -> int | None:
    """The driver CUDA version in ``nvidia-smi -q -x`` output, or ``None``."""
    match = _CUDA_VERSION.search(xml)
    if match is None:
        return None
    return int(match[1]) * CUDA_MAJOR_UNIT + int(match[2]) * CUDA_MINOR_UNIT


def _compute_caps(out: str) -> dict[int, list[int]]:
    """Compute capability ``[major, minor]`` per card index; a card that prints none is absent."""
    caps: dict[int, list[int]] = {}
    for index, parts in _numbered(out, _COMPUTE_FIELDS):
        if parts is None:
            continue
        major, _, minor = parts[1].partition(".")
        if major.isdigit() and minor.isdigit():
            caps[index] = [int(major), int(minor)]
    return caps


def _listed(out: str) -> list[_Listed | None]:
    """Every row of the card query, ``None`` for a row that does not parse.

    An address that more than one row prints names no card, so it is taken from every row
    that prints it.
    """
    rows = [
        None if parts is None else _listed_row(index, parts)
        for index, parts in _numbered(out, len(_CARD_COLUMNS))
    ]
    repeated = _repeated(row.pci for row in rows if row is not None)
    return [
        replace(row, pci=None) if row is not None and row.pci in repeated else row for row in rows
    ]


def _repeated(addresses: Iterable[PciAddress | None]) -> frozenset[PciAddress]:
    """The addresses that more than one row prints."""
    counts = Counter(a for a in addresses if a is not None)
    return frozenset(a for a, n in counts.items() if n > 1)


def _listed_row(index: int, parts: list[str]) -> _Listed:
    """One card row, each field read by its column name in the card query."""
    row = dict(zip(_CARD_COLUMNS, parts, strict=True))
    return _Listed(
        index,
        row["uuid"],
        row["name"],
        _as_int(row["memory.total"]),
        _as_int(row["memory.free"]),
        _as_pci(row["pci.bus_id"]),
    )


def _as_int(field: str) -> int | None:
    """A CSV field as an int, or ``None`` for nvidia-smi's [N/A]."""
    try:
        return int(field)
    except ValueError:
        return None


def _as_pci(field: str) -> PciAddress | None:
    """A CSV field as a bus address, or ``None`` for [N/A] or any text that is not one."""
    try:
        return PciAddress.parse(field)
    except ValueError:
        return None


def _numbered(out: str, fields: int) -> Iterator[tuple[int, list[str] | None]]:
    """(index, fields) for each CSV row; fields are ``None`` for a row that does not parse.

    A row parses when it has *fields* columns and an index. An index that prints [N/A]
    takes the row's position.
    """
    lines = [line for line in out.splitlines() if line.strip()]
    for position, line in enumerate(lines):
        parts = [p.strip() for p in line.split(",", fields - 1)]
        index = None if len(parts) != fields else _row_index(parts[0], position)
        yield (position, None) if index is None else (index, parts)


def _row_index(field: str, position: int) -> int | None:
    """The card index a row prints, its position for [N/A], or ``None`` for any other text."""
    return position if field == _NA else _as_int(field)


def _rows(out: str, fields: int) -> Iterator[tuple[int, list[str]]]:
    """(index, fields) for each CSV row of *fields* columns; a row with no index names no card."""
    for index, parts in _numbered(out, fields):
        if parts is not None and parts[0] != _NA:
            yield index, parts


def _parse_smi_output(out: str) -> dict[int, UtilSample]:
    """Parse six-column nvidia-smi CSV into UtilSample per index."""
    samples: dict[int, UtilSample] = {}
    for index, parts in _rows(out, _FIELDS):
        # Each column degrades on its own. nvidia-smi prints [N/A] for
        # utilization on some cards and inside some VMs, and dropping the row for
        # it threw away that card's memory reading too, so a GPU reporting its
        # VRAM perfectly well disappeared from the panel entirely.
        util = _as_int(parts[1])
        temperature = _as_int(parts[2])
        used_mib = _as_int(parts[3])
        total_mib = _as_int(parts[4])
        if used_mib is None or total_mib is None:
            continue
        total = total_mib * MIB
        samples[index] = UtilSample(
            index=index,
            utilization_pct=util,
            temperature_c=temperature,
            free_bytes=max(total - used_mib * MIB, 0),
            total_bytes=total,
            pci=_as_pci(parts[5]),
        )
    repeated = _repeated(s.pci for s in samples.values())
    return {i: replace(s, pci=None) if s.pci in repeated else s for i, s in samples.items()}
