"""A process-wide, counted hold that keeps macOS awake while an engine request runs."""

from __future__ import annotations

import contextlib
import ctypes
import logging
import sys
import threading
from collections.abc import Callable, Iterator
from enum import StrEnum
from typing import Any, Protocol

log = logging.getLogger(__name__)

_IOKIT_PATH = "/System/Library/Frameworks/IOKit.framework/IOKit"
_CORE_FOUNDATION_PATH = "/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation"
_ASSERTION_LEVEL_ON = 255
_UTF8 = 0x08000100
_ASSERTION_NAME = "lilbee: model load or generation"
_IO_RETURN_SUCCESS = 0


class AssertionKind(StrEnum):
    """The power assertion types the hold takes, named as IOKit spells them."""

    SYSTEM = "PreventSystemSleep"
    IDLE = "PreventUserIdleSystemSleep"


class PowerBackend(Protocol):
    """Creates and drops power assertions."""

    def create(self, kind: AssertionKind) -> int | None:
        """Take an assertion of *kind*; its handle, or None when the OS refuses."""
        ...

    def release(self, handle: int) -> None:
        """Drop the assertion that *handle* names."""
        ...


class NullBackend:
    """A backend for platforms with no sleep assertions."""

    def create(self, kind: AssertionKind) -> int | None:
        return 0

    def release(self, handle: int) -> None:
        return None


class IokitBackend:
    """Power assertions through the macOS IOKit C API."""

    def __init__(self, iokit: Any, core_foundation: Any) -> None:
        self._iokit = iokit
        self._cf = core_foundation
        self._cf.CFStringCreateWithCString.restype = ctypes.c_void_p
        self._cf.CFStringCreateWithCString.argtypes = [
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.c_uint32,
        ]
        self._cf.CFRelease.argtypes = [ctypes.c_void_p]
        self._iokit.IOPMAssertionCreateWithName.restype = ctypes.c_int32
        self._iokit.IOPMAssertionCreateWithName.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint32),
        ]
        self._iokit.IOPMAssertionRelease.restype = ctypes.c_int32
        self._iokit.IOPMAssertionRelease.argtypes = [ctypes.c_uint32]

    def create(self, kind: AssertionKind) -> int | None:
        kind_ref = self._cf_string(kind.value)
        name_ref = self._cf_string(_ASSERTION_NAME)
        handle = ctypes.c_uint32(0)
        try:
            rc = self._iokit.IOPMAssertionCreateWithName(
                kind_ref, _ASSERTION_LEVEL_ON, name_ref, ctypes.byref(handle)
            )
        finally:
            self._cf.CFRelease(kind_ref)
            self._cf.CFRelease(name_ref)
        return handle.value if rc == _IO_RETURN_SUCCESS else None

    def release(self, handle: int) -> None:
        self._iokit.IOPMAssertionRelease(handle)

    def _cf_string(self, text: str) -> int:
        return int(self._cf.CFStringCreateWithCString(None, text.encode(), _UTF8))


def _load_macos_libraries() -> tuple[Any, Any] | None:
    """The IOKit and CoreFoundation libraries, or None when either fails to load."""
    try:
        return (  # pragma: no cover - needs macOS
            ctypes.CDLL(_IOKIT_PATH),
            ctypes.CDLL(_CORE_FOUNDATION_PATH),
        )
    except OSError:
        return None


def default_backend(
    loader: Callable[[], tuple[Any, Any] | None] = _load_macos_libraries,
) -> PowerBackend:
    """The IOKit backend on macOS when its libraries load, else a backend that does nothing."""
    if sys.platform != "darwin":
        return NullBackend()
    libraries = loader()
    if libraries is None:
        log.warning("Cannot load the macOS power libraries; the Mac may sleep during a request")
        return NullBackend()
    return IokitBackend(*libraries)


class SleepHold:
    """A counted pair of power assertions: the first holder takes them, the last drops them."""

    def __init__(self, backend: PowerBackend) -> None:
        self._backend = backend
        self._lock = threading.Lock()
        self._count = 0
        self._handles: list[int] = []
        self._warned = False

    def acquire(self) -> None:
        """Add a holder; the first one takes both assertions."""
        with self._lock:
            if self._count == 0:
                self._handles = self._take_all()
            self._count += 1

    def release(self) -> None:
        """Remove a holder; the last one drops both assertions."""
        with self._lock:
            if self._count == 0:
                raise ValueError("release of a sleep hold that no one holds")
            self._count -= 1
            if self._count == 0:
                handles, self._handles = self._handles, []
                for handle in handles:
                    self._backend.release(handle)

    @contextlib.contextmanager
    def held(self) -> Iterator[None]:
        """Hold for the length of the block."""
        self.acquire()
        try:
            yield
        finally:
            self.release()

    def _take_all(self) -> list[int]:
        """Both assertions, or none: a refused one drops the one already taken."""
        handles: list[int] = []
        for kind in AssertionKind:
            try:
                handle = self._backend.create(kind)
            except (OSError, ValueError, ctypes.ArgumentError):
                handle = None
            if handle is None:
                if not self._warned:
                    self._warned = True
                    log.warning("Cannot hold the Mac awake (%s refused); it may sleep", kind.value)
                for taken in handles:
                    self._backend.release(taken)
                return []
            handles.append(handle)
        return handles


PROCESS_HOLD = SleepHold(default_backend())
