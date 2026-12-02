"""The PCI bus address of a GPU, the one identity every reader of that GPU can share."""

from __future__ import annotations

import re
from dataclasses import dataclass

_ADDRESS_PATTERN = re.compile(
    r"(?:(?P<domain>[0-9a-f]{4,8}):)?"
    r"(?P<bus>[0-9a-f]{2}):(?P<device>[0-9a-f]{2})\.(?P<function>[0-9a-f])",
    re.IGNORECASE,
)
_HEX_BASE = 16
_DEFAULT_DOMAIN = "0"
_MAX_DOMAIN = 0xFFFF_FFFF
_MAX_BUS = 0xFF
_MAX_DEVICE = 0x1F
_MAX_FUNCTION = 0x7


@dataclass(frozen=True, slots=True)
class PciAddress:
    """One PCI function as ``domain:bus:device.function``, in lower case.

    ``parse`` is the one way to build it from text. It accepts the forms the tools
    print: a four to eight digit domain (nvidia-smi writes ``00000000:01:00.0``), no
    domain (``01:00.0``, domain 0) and either letter case. Text that is not an
    address raises ``ValueError``, so no value of this type holds a guess.
    """

    domain: int
    bus: int
    device: int
    function: int

    def __post_init__(self) -> None:
        limits = (
            ("domain", self.domain, _MAX_DOMAIN),
            ("bus", self.bus, _MAX_BUS),
            ("device", self.device, _MAX_DEVICE),
            ("function", self.function, _MAX_FUNCTION),
        )
        for field, value, limit in limits:
            if not 0 <= value <= limit:
                raise ValueError(f"PCI {field} out of range: {value}")

    @classmethod
    def parse(cls, text: str) -> PciAddress:
        """Build the address named by ``text``, or raise ``ValueError``."""
        match = _ADDRESS_PATTERN.fullmatch(text.strip())
        if match is None:
            raise ValueError(f"not a PCI address: {text!r}")
        return cls(
            domain=int(match["domain"] or _DEFAULT_DOMAIN, _HEX_BASE),
            bus=int(match["bus"], _HEX_BASE),
            device=int(match["device"], _HEX_BASE),
            function=int(match["function"], _HEX_BASE),
        )

    def __str__(self) -> str:
        return f"{self.domain:04x}:{self.bus:02x}:{self.device:02x}.{self.function:x}"


def read_pci(field: object) -> PciAddress | None:
    """A tool's field as a bus address, or ``None`` for [N/A], a missing key or any other text."""
    if not isinstance(field, str):
        return None
    try:
        return PciAddress.parse(field)
    except ValueError:
        return None
