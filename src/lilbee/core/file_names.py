"""Which file names are legal on every platform."""

from __future__ import annotations

import string

from lilbee.core.text import strip_control_characters

# Names Windows gives to devices, with or without an extension, in any letter case.
DEVICE_NAMES = frozenset(
    {"CON", "PRN", "AUX", "NUL", "CONIN$", "CONOUT$"}
    | {f"{port}{n}" for port in ("COM", "LPT") for n in [*string.digits, "¹", "²", "³"]}
)
# Path separators, and the mark after a Windows drive or before a file stream.
_PATH_MARKS = frozenset("/\\:")
_EXTENSION_MARK = "."
_IGNORED_ENDS = " ."


def is_device_name(name: str) -> bool:
    """True when Windows takes *name* for a device, whatever its suffix."""
    return name.split(_EXTENSION_MARK)[0].rstrip(" ").upper() in DEVICE_NAMES


def is_plain_file_name(name: str) -> bool:
    """True when *name* is one file name on every platform: no path, drive, stream or device."""
    if not name.strip(_IGNORED_ENDS) or not _PATH_MARKS.isdisjoint(name):
        return False
    return strip_control_characters(name) == name and not is_device_name(name)
