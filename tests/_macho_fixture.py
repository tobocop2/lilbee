"""A thin arm64 Mach-O library whose load commands name the libraries it loads."""

from __future__ import annotations

import struct
import sys
from pathlib import Path

LC_LOAD_DYLIB = 0xC
LC_LOAD_WEAK_DYLIB = 0x80000018
_LC_UUID = 0x1B
_CPU_ARM64 = 0x0100000C
_MH_DYLIB = 6

CORE_GRAPHICS = "/System/Library/Frameworks/CoreGraphics.framework/Versions/A/CoreGraphics"
METAL = "/System/Library/Frameworks/Metal.framework/Versions/A/Metal"


def _dylib_command(command: int, name: str) -> bytes:
    text = name.encode() + b"\0"
    size = (24 + len(text) + 7) // 8 * 8
    return struct.pack("<IIIIII", command, size, 24, 0, 0, 0) + text.ljust(size - 24, b"\0")


def macho_file(*libraries: str, command: int = LC_LOAD_DYLIB) -> bytes:
    """A Mach-O that loads each of *libraries*, after one load command of another kind."""
    commands = [struct.pack("<II16x", _LC_UUID, 24)]
    commands += [_dylib_command(command, name) for name in libraries]
    body = b"".join(commands)
    header = struct.pack(
        "<IIIIIIII", 0xFEEDFACF, _CPU_ARM64, 0, _MH_DYLIB, len(commands), len(body), 0, 0
    )
    return header + body


def metal_library() -> bytes:
    """A Metal backend as the build links it: Metal, and CoreGraphics for macOS 14."""
    return macho_file(METAL, CORE_GRAPHICS)


if __name__ == "__main__":
    # For the shell tests: write a Metal backend to argv[1], with no CoreGraphics if "bare".
    library = macho_file(METAL) if "bare" in sys.argv[2:] else metal_library()
    Path(sys.argv[1]).write_bytes(library)
