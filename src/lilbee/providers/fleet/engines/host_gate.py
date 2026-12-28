"""The answer an engine gives about whether the host can run it."""

from __future__ import annotations

from dataclasses import dataclass

from lilbee.providers.fleet.gpu_select import PCIVendorID
from lilbee.providers.fleet.host_caps import Feature, HostCaps, NpuVendor

# The order is the order a reason names them in.
_GPU_NAMES = {PCIVendorID.AMD: "AMD", PCIVendorID.INTEL: "Intel", PCIVendorID.NVIDIA: "NVIDIA"}


@dataclass(frozen=True)
class HostGate:
    """Whether the host can run an engine; ``known`` is false when a field could not be read.

    An unknown field neither passes nor refuses: ``ok`` stays true so an explicit
    choice and a catalog row stand, and ``auto_selectable`` is false so the engine
    is never picked for the user. ``reason`` says why in both cases.
    ``lists_models`` is false when the engine runs here but none of its catalog models do.
    ``hidden_text`` replaces ``reason`` in the catalog text for those hidden models.
    """

    ok: bool
    reason: str = ""
    known: bool = True
    lists_models: bool = True
    hidden_text: str = ""

    @property
    def auto_selectable(self) -> bool:
        """True only when every field the gate reads is known and present."""
        return self.ok and self.known


def gate_on(*features: Feature) -> HostGate:
    """A refusal if a known feature is absent, unknown if one is unreadable, else a pass."""
    for feature in features:
        if feature.known and not feature.present:
            return HostGate(False, feature.reason)
    for feature in features:
        if not feature.known:
            return HostGate(True, feature.reason, known=False)
    return HostGate(True)


PASS = HostGate(True)
PLATFORM_UNREAD = HostGate(
    True, "The OS or CPU architecture of this computer could not be read.", known=False
)


def gpu_vendor_names(host: HostCaps) -> list[str]:
    """The GPU makers *host* shows: display controllers, and AMD compute cards."""
    found = set(host.display_vendors)
    if host.gpus:
        found.add(PCIVendorID.NVIDIA)
    if host.amd_gfx:
        found.add(PCIVendorID.AMD)
    return [name for vendor, name in _GPU_NAMES.items() if vendor in found]


def nvidia_gap(host: HostCaps) -> str:
    """Why *host*, with no card in its NVIDIA answer, may have one; empty when it has none.

    A computer that shows an AMD or Intel display controller and no NVIDIA one has none.
    """
    shows_nvidia = PCIVendorID.NVIDIA in host.display_vendors
    if not shows_nvidia and host.display_vendors & {PCIVendorID.AMD, PCIVendorID.INTEL}:
        return ""
    if not host.nvidia_known:
        cause = f"{host.nvidia_reason[0].upper()}{host.nvidia_reason[1:]}"
        return f"{cause}, so lilbee installs the CPU build."
    if shows_nvidia:
        return (
            "lilbee found no usable NVIDIA driver for the NVIDIA GPU of this computer, "
            "so lilbee installs the CPU build."
        )
    return ""


def cpu_build_gate(
    host: HostCaps, reason: str, *, engine: str, build_exists: bool = True
) -> HostGate:
    """A pass that says why the CPU build installs on a computer that has, or may have, a GPU.

    *reason* stands for a computer with an NVIDIA card, and *engine* names the engine for a
    GPU it has no build for.
    """
    if host.gpus or not (build_exists or host.nvidia_known):
        return HostGate(True, reason)
    if build_exists and (gap := nvidia_gap(host)):
        return HostGate(True, gap)
    vendors = gpu_vendor_names(host)
    if not vendors:
        return PASS
    return HostGate(
        True,
        f"{engine} has no build for the {vendors[0]} GPU of this computer, "
        "so lilbee installs the CPU build.",
    )


def npu_gate(host: HostCaps, vendor: NpuVendor, generation: str | None = None) -> HostGate:
    """Whether *host* has an NPU of *vendor*, and of *generation* when one is named.

    An NPU list that could not be read is unknown, not absent. So is an NPU of the right
    vendor whose generation the host does not say. A Qualcomm accelerator on Linux is
    never a Snapdragon X NPU: the Linux class lists data-centre cards under that vendor.
    """
    if not host.npu_known:
        return HostGate(True, host.npu_reason, known=False)
    mine = [npu for npu in host.npus if npu.vendor is vendor]
    if vendor is NpuVendor.QUALCOMM and mine:
        return HostGate(False, f"{mine[0].name} found, which is not a Snapdragon X NPU.")
    if not mine:
        return HostGate(False, f"This computer has no {vendor.value} NPU.")
    if generation is None or any(npu.generation == generation for npu in mine):
        return PASS
    if any(npu.generation is None for npu in mine):
        return HostGate(
            True, f"The generation of the {mine[0].name} could not be read.", known=False
        )
    return HostGate(False, f"{mine[0].name} is not {generation}.")
