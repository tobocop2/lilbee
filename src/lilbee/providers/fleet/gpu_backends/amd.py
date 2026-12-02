"""ROCm/HIP GPU utilization via rocm-smi (preferred) or amd-smi (fallback).

rocm-smi leads because it reports power draw, the board power cap, and VRAM in
one call; amd-smi (checked on AMDSMI 26.0.2 / MI300X) exposes no power cap in
metric or static output, so its path cannot derive power-based activity and
reports the raw busy flag instead."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

from lilbee.providers.fleet.gpu_backends.base import (
    UtilSample,
    extract_int,
    find_metric,
    parse_device_index,
    run_smi,
)
from lilbee.providers.fleet.gpu_select import PCIVendorID
from lilbee.providers.fleet.pci import PciAddress, read_pci

if TYPE_CHECKING:
    from lilbee.providers.fleet.gpu_stats import DeviceLike

_TOOL_AMD_SMI = "amd-smi"
_TOOL_ROCM_SMI = "rocm-smi"

_AMD_SMI_ARGS = ("metric", "--usage", "--temperature", "--json")
_AMD_SMI_LIST_ARGS = ("list", "--json")
_AMD_SMI_STATIC_ARGS = ("static", "--asic", "--json")
_ROCM_SMI_ARGS = (
    "--showuse",
    "--showmeminfo",
    "vram",
    "--showtemp",
    "--showpower",
    "--showmaxpower",
    "--showbus",
    "--showproductname",
    "--json",
)

# rocm-smi key names for VRAM (byte values).
_ROCM_VRAM_TOTAL_KEY = "VRAM Total Memory (B)"
_ROCM_VRAM_USED_KEY = "VRAM Total Used Memory (B)"

# The bus address and the product name are keys of the same per-card object as the readings.
_ROCM_BUS_KEY = "PCI Bus"
# rocm-smi spells the name key "Card series" up to ROCm 6.1 and "Card Series" from 6.2.
_ROCM_NAME_KEYS = ("Card Series", "Card series")
_AMD_SMI_BDF_KEY = "bdf"
_AMD_SMI_NAME_KEY = "market_name"

# amdgpu reports 100% busy whenever a compute context is resident, idle or not,
# so power draw as a fraction of the board cap is the activity signal on AMD.
# Consumer cards report "Average Graphics Package Power"; datacenter cards
# (MI300X) report "Current Socket Graphics Package Power".
_ROCM_POWER_KEYS = (
    "Average Graphics Package Power (W)",
    "Current Socket Graphics Package Power (W)",
)
_ROCM_POWER_CAP_KEYS = ("Max Graphics Package Power (W)",)

_TIMEOUT_S = 5.0


class AmdBackend:
    """ROCm/HIP util via rocm-smi, falling back to amd-smi."""

    pci_vendor = PCIVendorID.AMD

    def sample(self, indices: frozenset[int]) -> dict[int, UtilSample]:
        result = _rocm_smi_samples(indices)
        if indices <= result.keys():
            return result
        # rocm-smi missed a device (a partial failure keeps its other rows): amd-smi fills the gap.
        return {**_amd_smi_samples(indices), **result}


@dataclass(frozen=True)
class AmdCard:
    """One card the tool lists: its product name ("" when the tool prints none) and its reading."""

    name: str
    sample: UtilSample


def cards() -> list[AmdCard]:
    """Every card the tool lists, rocm-smi first, else amd-smi."""
    listed = _rocm_cards(_rocm_smi_output())
    if listed:
        return listed
    addresses = _amd_smi_addresses(run_smi(_TOOL_AMD_SMI, list(_AMD_SMI_LIST_ARGS), _TIMEOUT_S))
    names = _amd_smi_names(run_smi(_TOOL_AMD_SMI, list(_AMD_SMI_STATIC_ARGS), _TIMEOUT_S))
    samples = _parse_amd_smi(_amd_smi_output(), None, addresses).values()
    return [AmdCard(names.get(s.index, ""), s) for s in samples]


def match_cards(
    devices: Sequence[DeviceLike],
    listed: Sequence[AmdCard],
    addresses: Mapping[int, PciAddress] | None = None,
) -> dict[int, AmdCard]:
    """The card of each engine device, by device index.

    Every listed card counts, with or without an address or a name. A device with an address in
    *addresses* pairs with the one card that prints it. The others pair with a card when each
    is the only one the other matches by name. When the tool lists as many cards as the engine
    has devices and one of each is left, they pair. A card two devices claim goes to neither.
    """
    return {i: listed[row] for i, row in _pairs(devices, listed, addresses or {}).items()}


def set_cards(
    devices: Sequence[DeviceLike],
    listed: Sequence[AmdCard],
    addresses: Mapping[int, PciAddress] | None = None,
) -> dict[int, AmdCard]:
    """``match_cards``, plus every other card of an equal count under the devices left over.

    For a figure that is a mean or a maximum: the set of cards is the set of devices, so which
    card belongs to which device does not change it.
    """
    pairs = _pairs(devices, listed, addresses or {})
    paired = {i: listed[row] for i, row in pairs.items()}
    if len(devices) != len(listed):
        return paired
    free_rows = [c for r, c in enumerate(listed) if r not in pairs.values()]
    free_devices = [d.index for d in devices if d.index not in pairs]
    return paired | dict(zip(free_devices, free_rows, strict=True))


def _keyed_pairs(
    devices: Sequence[DeviceLike], listed: Sequence[AmdCard], addresses: Mapping[int, PciAddress]
) -> dict[int, int]:
    """Device index to position in *listed*, for each device that is the only one to claim a card.

    A device claims the one card that prints its address. A card two devices claim goes to none.
    """
    claims = {}
    for d in devices:
        address = addresses.get(d.index)
        rows = [r for r, c in enumerate(listed) if address is not None and c.sample.pci == address]
        if len(rows) == 1:
            claims[d.index] = rows[0]
    return {i: r for i, r in claims.items() if list(claims.values()).count(r) == 1}


def _pairs(
    devices: Sequence[DeviceLike], listed: Sequence[AmdCard], addresses: Mapping[int, PciAddress]
) -> dict[int, int]:
    """Device index to position in *listed*, for each device that has a card."""
    pairs = _keyed_pairs(devices, listed, addresses)
    open_devices = [d for d in devices if d.index not in pairs]
    open_rows = [r for r in range(len(listed)) if r not in pairs.values()]
    hits = {
        d.index: [r for r in open_rows if _same_card(d.name, listed[r].name)] for d in open_devices
    }
    pairs |= {
        i: rows[0]
        for i, rows in hits.items()
        if len(rows) == 1 and sum(rows[0] in other for other in hits.values()) == 1
    }
    free_devices = [d.index for d in devices if d.index not in pairs]
    free_rows = [r for r in range(len(listed)) if r not in pairs.values()]
    if len(devices) == len(listed) and len(free_devices) == len(free_rows) == 1:
        pairs[free_devices[0]] = free_rows[0]
    return pairs


_PLACEHOLDER = "unknown"
_BRACKETED = re.compile(r"\[(.+)\]")
_RADV_SUFFIX = re.compile(r" \(RADV [A-Z0-9_]+(?: \(LLVM [0-9.]+\))?\)$")


def _name_keys(name: str) -> list[str]:
    """The lower-case alternatives of a product name, without the chip code or ``AMD``.

    ``Navi 31 [Radeon RX 7900 XT/7900 XTX]`` gives ``radeon rx 7900 xt`` and ``7900 xtx``.
    """
    bracketed = _BRACKETED.search(name)
    keys = []
    for part in (bracketed[1] if bracketed else name).lower().split("/"):
        words = part.split()
        key = " ".join(words[1:] if words[:1] == ["amd"] else words)
        if key:
            keys.append(key)
    return keys


def _ends_with_words(text: str, tail: str) -> bool:
    return f" {text}".endswith(f" {tail}")


def _same_card(engine_name: str, tool_name: str) -> bool:
    """Whether the tool name lists the engine name: equal keys, or a later alternative ends it.

    A device name that says no card (first word ``unknown``) lists no card.
    """
    ours = [
        k for k in _name_keys(_RADV_SUFFIX.sub("", engine_name)) if k.split()[0] != _PLACEHOLDER
    ]
    theirs = _name_keys(tool_name)
    return any(a == b for a in ours for b in theirs) or any(
        _ends_with_words(a, b) for a in ours for b in theirs[1:]
    )


def _amd_smi_addresses(raw: str) -> dict[int, PciAddress]:
    """The bus address of each card in ``amd-smi list --json``, by that tool's card index."""
    addresses: dict[int, PciAddress] = {}
    for item in _amd_smi_items(raw) or []:
        index = extract_int(item, ("gpu",))
        address = read_pci(item.get(_AMD_SMI_BDF_KEY))
        if index is not None and address is not None:
            addresses[index] = address
    return addresses


def _amd_smi_names(raw: str) -> dict[int, str]:
    """The product name of each card in ``amd-smi static --asic --json``, by the tool's index."""
    names: dict[int, str] = {}
    for item in _amd_smi_items(raw) or []:
        asic = item.get("asic")
        name = asic.get(_AMD_SMI_NAME_KEY) if isinstance(asic, dict) else None
        index = extract_int(item, ("gpu",))
        if index is not None and isinstance(name, str):
            names[index] = name
    return names


def _amd_smi_output() -> str:
    """amd-smi JSON stdout, or "" when it can't run."""
    return run_smi(_TOOL_AMD_SMI, list(_AMD_SMI_ARGS), _TIMEOUT_S)


def _rocm_smi_output() -> str:
    """rocm-smi JSON stdout, or "" when it can't run."""
    return run_smi(_TOOL_ROCM_SMI, list(_ROCM_SMI_ARGS), _TIMEOUT_S)


def _amd_smi_items(raw: str) -> list[dict[str, object]] | None:
    """The per-card objects of amd-smi JSON, or ``None`` when it holds none."""
    if not raw:
        return None
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        return None
    # amd-smi --json emits a list of GPU objects, {"gpu": [...]}, or
    # {"gpu_data": [...]} (AMDSMI 26.x, seen on MI300X).
    items = data if isinstance(data, list) else None
    if isinstance(data, dict):
        wrapped = data.get("gpu_data") or data.get("gpu", [])
        items = wrapped if isinstance(wrapped, list) else None
    return None if items is None else [i for i in items if isinstance(i, dict)]


def _parse_amd_smi(
    raw: str,
    indices: frozenset[int] | None,
    addresses: Mapping[int, PciAddress] | None = None,
) -> dict[int, UtilSample]:
    """Parse amd-smi JSON into UtilSample per index (all indices when ``None``), or {} on failure.

    *addresses* maps each card index to the bus address ``amd-smi list`` printed for it.

    amd-smi nests the same readings differently across versions: flat
    ({"gfx_activity": 72}), value-wrapped ({"gfx_activity": {"value": 72}}), or under
    a block ({"usage": {"gfx_activity": {"value": 72}}, "temperature": {"edge":
    {"value": 61}}}). ``find_metric`` reads any of these by key at any depth. The
    index-carrying key ("gpu") is read at the top level so a nested "gpu" block
    can't be mistaken for it.
    """
    items = _amd_smi_items(raw)
    if items is None:
        return {}
    samples: dict[int, UtilSample] = {}
    for item in items:
        raw_index = item.get("gpu") if "gpu" in item else item.get("id", -1)
        index = extract_int({"i": raw_index}, ("i",))
        if index is None or (indices is not None and index not in indices):
            continue
        util = find_metric(item, ("gfx_activity", "gfx_busy_percent", "gpu_activity"))
        temp_block = item.get("temperature")
        if isinstance(temp_block, dict):
            temp = find_metric(temp_block, ("edge", "junction", "hotspot"))
        else:
            temp = find_metric(item, ("temperature_c", "temp_edge"))
        # VRAM not reliably present in metric mode; leave 0 so the orchestrator
        # keeps structural VRAM.
        samples[index] = UtilSample(
            index=index,
            utilization_pct=util,
            temperature_c=temp,
            free_bytes=0,
            total_bytes=0,
            pci=None if addresses is None else addresses.get(index),
        )
    return samples


def _parse_rocm_smi(raw: str, indices: frozenset[int] | None) -> dict[int, UtilSample]:
    """Parse rocm-smi JSON into UtilSample per index (all indices when ``None``), or {}.

    utilization_pct is power draw as a percent of the board power cap when both
    keys are present; the busy flag is the fallback for older rocm-smi output.
    VRAM is parsed when the rocm-smi VRAM keys are present (byte values);
    absent keys leave free_bytes/total_bytes as 0 (structural-fallback sentinel).
    """
    if not raw:
        return {}
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        return {}
    # rocm-smi --json emits {"card0": {...}, "card1": {...}} or {"GPU[0]": {...}}.
    if not isinstance(data, dict):
        return {}
    samples: dict[int, UtilSample] = {}
    for key, val in data.items():
        if not isinstance(val, dict):
            continue
        index = parse_device_index(key)
        if index is None or (indices is not None and index not in indices):
            continue
        util = extract_int(val, ("GPU use (%)", "GPU_UTIL", "gfx_activity"))
        power = extract_int(val, _ROCM_POWER_KEYS)
        cap = extract_int(val, _ROCM_POWER_CAP_KEYS)
        if power is not None and cap:
            util = min(100, round(power * 100 / cap))
        # Datacenter cards (MI300X) have no edge sensor; junction carries it.
        temp = extract_int(
            val,
            (
                "Temperature (Sensor edge) (C)",
                "Temperature (Sensor junction) (C)",
                "temp_edge",
                "temp",
            ),
        )
        # VRAM keys carry byte strings; parse when present.
        total_b = extract_int(val, (_ROCM_VRAM_TOTAL_KEY,))
        used_b = extract_int(val, (_ROCM_VRAM_USED_KEY,))
        if total_b is not None:
            free_b = max(total_b - (used_b or 0), 0)
        else:
            total_b = 0
            free_b = 0
        samples[index] = UtilSample(
            index=index,
            utilization_pct=util,
            temperature_c=temp,
            free_bytes=free_b,
            total_bytes=total_b,
            pci=read_pci(val.get(_ROCM_BUS_KEY)),
        )
    return samples


def _rocm_cards(raw: str) -> list[AmdCard]:
    """The cards of rocm-smi JSON, with their product names."""
    names = _rocm_names(raw)
    return [AmdCard(names.get(s.index, ""), s) for s in _parse_rocm_smi(raw, None).values()]


def _rocm_names(raw: str) -> dict[int, str]:
    """The product name of each card in rocm-smi JSON, by the tool's card index."""
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        return {}
    rows = data.items() if isinstance(data, dict) else ()
    return {
        i: str(v[key])
        for k, v in rows
        if isinstance(v, dict) and (i := parse_device_index(k)) is not None
        for key in _ROCM_NAME_KEYS
        if key in v
    }


def _amd_smi_samples(indices: frozenset[int]) -> dict[int, UtilSample]:
    return _parse_amd_smi(_amd_smi_output(), indices)


def _rocm_smi_samples(indices: frozenset[int]) -> dict[int, UtilSample]:
    return _parse_rocm_smi(_rocm_smi_output(), indices)
