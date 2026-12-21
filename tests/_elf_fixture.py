"""A minimal 64-bit ELF shared object that needs the libraries it is given."""

from __future__ import annotations

import struct

_HEADER_BYTES = 64
_SECTION_BYTES = 64
_SHT_STRTAB = 3
_SHT_DYNAMIC = 6
_DT_NEEDED = 1


def elf_file(needed: list[str], *, section_headers: bool = True) -> bytes:
    """The bytes of an ELF64 file whose dynamic section lists *needed*, in order.

    With *section_headers* false the file has none, as a stripped-to-the-bone file does.
    """
    strings = b"\0"
    offsets = []
    for name in needed:
        offsets.append(len(strings))
        strings += name.encode("ascii") + b"\0"
    dynamic = b"".join(struct.pack("<qQ", _DT_NEEDED, offset) for offset in offsets)
    dynamic += struct.pack("<qQ", 0, 0)
    strings_at = _HEADER_BYTES
    dynamic_at = (strings_at + len(strings) + 7) // 8 * 8
    sections_at = dynamic_at + len(dynamic)
    count = 3 if section_headers else 0
    ident = b"\x7fELF" + bytes([2, 1, 1, 0]) + bytes(8)
    header = ident + struct.pack(
        "<HHIQQQIHHHHHH", 3, 62, 1, 0, 0, sections_at, 0, _HEADER_BYTES, 56, 0, 64, count, 0
    )
    body = header + strings.ljust(dynamic_at - strings_at, b"\0") + dynamic
    if not section_headers:
        return body
    table = bytes(_SECTION_BYTES)
    table += struct.pack("<IIQQQQIIQQ", 0, _SHT_STRTAB, 0, 0, strings_at, len(strings), 0, 0, 1, 0)
    table += struct.pack(
        "<IIQQQQIIQQ", 0, _SHT_DYNAMIC, 0, 0, dynamic_at, len(dynamic), 1, 0, 8, 16
    )
    return body + table
