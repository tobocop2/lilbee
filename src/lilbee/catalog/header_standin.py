"""A sparse local stand-in for a remote GGUF: its real header at its real size.

The planner judges the stand-in as it judges a downloaded file, without the weights.
The name ends in ``.standin``, so no model scan reads it, and it lives only for one judgement.
"""

from __future__ import annotations

import logging
import os
import sys
import tempfile
import threading
import time
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from http import HTTPStatus
from pathlib import Path
from typing import BinaryIO

import httpx

from lilbee.catalog.header_probe import UnsoundHeaderError, complete_header
from lilbee.catalog.types import status_can_pass

log = logging.getLogger(__name__)

# The largest header measured in the picks is 16 MB.
_MAX_HEADER_BYTES = 64 * 1024**2
_MAX_FILE_BYTES = 2 * 1024**4
_FETCH_TIME_LIMIT_S = 60.0
_REQUEST_TIMEOUT_S = 10.0
_FIRST_PARSE_BYTES = 256 * 1024
_PARSE_STEP_BYTES = 2 * 1024**2
_STANDIN_SUFFIX = ".standin"
# The planner finds a projector by this name.
PROJECTOR_SUFFIX = "-mmproj.gguf"
_SPARSE_PROBE_BYTES = 16 * 1024**2
# Disk blocks a sparse file may hold beyond its written bytes.
_ALLOCATION_SLACK_BYTES = 1024**2


class CutShortHeaderError(UnsoundHeaderError):
    """The whole served file ends before its header does."""


class HeaderUnreadError(OSError):
    """A header read failed for a reason that can pass."""


class ByteBudget:
    """The bytes that header reads may still download, shared by threads."""

    def __init__(self, limit: int) -> None:
        self.remaining = limit
        self._lock = threading.Lock()

    def spend(self, count: int) -> bool:
        """Take *count* bytes that were downloaded; False once more than the limit."""
        with self._lock:
            self.remaining -= count
            return self.remaining >= 0


def fetch_header(
    blob_url: str,
    size: int,
    *,
    headers: Mapping[str, str] | None = None,
    budget: ByteBudget | None = None,
) -> bytes | None:
    """The header bytes of the GGUF of *size* bytes at *blob_url*, or None.

    Stops at the end of the header or the end of *budget*. A web page in place of the file
    and a refused request give None. Raises ``HeaderUnreadError`` for a failure that can
    pass, ``UnsoundHeaderError`` at once for a header that cannot be sized, lies about
    *size* or passes the byte limit, and ``CutShortHeaderError`` for a file that ends
    inside its header.
    """
    if not 0 < size <= _MAX_FILE_BYTES:
        return None
    if budget is not None and budget.remaining <= 0:
        return None
    wanted = {**(headers or {}), "Range": f"bytes=0-{_MAX_HEADER_BYTES - 1}"}
    try:
        with httpx.stream(
            "GET", blob_url, headers=wanted, timeout=_REQUEST_TIMEOUT_S, follow_redirects=True
        ) as response:
            if status_can_pass(response.status_code):
                raise HeaderUnreadError(f"HTTP {response.status_code}")
            if response.status_code >= HTTPStatus.BAD_REQUEST:
                return None
            return _read_header(response.iter_bytes(), size, budget)
    except UnsoundHeaderError:
        raise
    except httpx.TransportError as exc:
        raise HeaderUnreadError(type(exc).__name__) from exc
    except (httpx.HTTPError, httpx.InvalidURL, ValueError) as exc:
        log.debug("Header fetch failed for %s: %s", blob_url, type(exc).__name__)
        return None


def _read_header(chunks: Iterator[bytes], size: int, budget: ByteBudget | None) -> bytes | None:
    """The complete header at the front of *chunks*, or None within the limits."""
    deadline = time.monotonic() + _FETCH_TIME_LIMIT_S
    blob = bytearray()
    next_parse = _FIRST_PARSE_BYTES
    for chunk in chunks:
        blob += chunk
        if budget is not None and not budget.spend(len(chunk)):
            return None
        if time.monotonic() > deadline:
            raise HeaderUnreadError("the time limit ended")
        if len(blob) > _MAX_HEADER_BYTES:
            raise UnsoundHeaderError("the header passes the byte limit")
        if len(blob) >= next_parse:
            found = complete_header(bytes(blob), size)
            if found is not None:
                return found
            next_parse = len(blob) + _PARSE_STEP_BYTES
    found = complete_header(bytes(blob), size)
    if found is None and len(blob) >= size:
        raise CutShortHeaderError("the file ends inside its header")
    return found


@contextmanager
def sparse_standin(
    header: bytes, size: int, folder: Path, *, suffix: str = _STANDIN_SUFFIX
) -> Iterator[Path | None]:
    """A sparse file in *folder* with *header* at its start and *size* bytes, then removed.

    Yields None, and writes nothing large, where the file system makes no sparse file.
    """
    path = _new_file(folder, suffix)
    if path is None:
        yield None
        return
    try:
        yield path if _fill(path, header, size) else None
    finally:
        path.unlink(missing_ok=True)


def _new_file(folder: Path, suffix: str) -> Path | None:
    """An empty file of its own in *folder*, or None when the folder takes no file."""
    try:
        folder.mkdir(parents=True, exist_ok=True)
        handle, name = tempfile.mkstemp(suffix=suffix, dir=folder)
    except OSError as exc:
        log.debug("No stand-in: %s takes no file: %s", folder, exc)
        return None
    os.close(handle)
    return Path(name)


def _fill(path: Path, header: bytes, size: int) -> bool:
    """Write the stand-in into *path*; a small trial proves first that the file stays sparse."""
    try:
        if not _extends_sparsely(path, b"", _SPARSE_PROBE_BYTES):
            return False
        return _extends_sparsely(path, header, size)
    except OSError as exc:
        log.debug("No stand-in: %s cannot be filled: %s", path, exc)
        return False


def _extends_sparsely(path: Path, head: bytes, size: int) -> bool:
    """Write *head*, extend *path* to *size*, and report whether only *head* takes disk."""
    with path.open("wb") as handle:
        _mark_sparse(handle.fileno())
        handle.write(head)
        if size > len(head):
            _extend(handle, size)
    allocated = _allocated_bytes(path)
    if allocated <= len(head) + _ALLOCATION_SLACK_BYTES:
        return True
    log.debug("No stand-in: %d bytes of %s take %d bytes on disk", size, path, allocated)
    return False


def _extend(handle: BinaryIO, size: int) -> None:
    """Extend the file to *size* bytes without disk for the gap."""
    if sys.platform != "win32":
        # On APFS a byte written past the end can put the whole gap on disk.
        handle.truncate(size)
        return
    # On Windows truncate() writes every zero of the gap.
    handle.seek(size - 1)
    handle.write(b"\0")


def _mark_sparse(descriptor: int) -> None:
    """Set the NTFS sparse attribute; other systems need none. Raises OSError on a refusal."""
    if sys.platform != "win32":
        return
    import ctypes
    import msvcrt

    fsctl_set_sparse = 0x900C4
    returned = ctypes.c_ulong(0)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    done = kernel32.DeviceIoControl(
        ctypes.c_void_p(msvcrt.get_osfhandle(descriptor)),
        fsctl_set_sparse,
        None,
        0,
        None,
        0,
        ctypes.byref(returned),
        None,
    )
    if not done:
        raise ctypes.WinError(ctypes.get_last_error())


def _allocated_bytes(path: Path) -> int:
    """The bytes *path* takes on disk."""
    if sys.platform != "win32":
        return path.stat().st_blocks * 512
    import ctypes

    high = ctypes.c_ulong(0)
    low = ctypes.windll.kernel32.GetCompressedFileSizeW(str(path), ctypes.byref(high))
    return (high.value << 32) + (low & 0xFFFFFFFF)
