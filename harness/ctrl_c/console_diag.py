"""Child-side diagnostics for the Windows Ctrl+C harness.

`install()` wraps os.write so that the first line a child writes with READY in
it is preceded by one DIAG line. The line names the SIGINT disposition that
Python holds, the processes attached to the console, and whether the console
input still turns Ctrl+C into an event (ENABLE_PROCESSED_INPUT). A lost event
can then be traced to one of them.
"""

from __future__ import annotations

import ctypes
import os
import signal

_ENABLE_PROCESSED_INPUT = 1
_GENERIC_READ_WRITE = 0xC0000000
_SHARE_READ_WRITE = 3
_OPEN_EXISTING = 3
_MAX_PIDS = 64


def diag_line() -> str:
    k = ctypes.WinDLL("kernel32", use_last_error=True)
    k.CreateFileW.restype = ctypes.c_void_p
    k.CreateFileW.argtypes = [
        ctypes.c_wchar_p,
        ctypes.c_ulong,
        ctypes.c_ulong,
        ctypes.c_void_p,
        ctypes.c_ulong,
        ctypes.c_ulong,
        ctypes.c_void_p,
    ]
    k.GetConsoleMode.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_ulong)]
    k.CloseHandle.argtypes = [ctypes.c_void_p]
    k.GetConsoleWindow.restype = ctypes.c_void_p
    pids = (ctypes.c_ulong * _MAX_PIDS)()
    count = k.GetConsoleProcessList(pids, _MAX_PIDS)
    handle = k.CreateFileW(
        "CONIN$", _GENERIC_READ_WRITE, _SHARE_READ_WRITE, None, _OPEN_EXISTING, 0, None
    )
    processed: bool | None = None
    if handle not in (None, ctypes.c_void_p(-1).value):
        mode = ctypes.c_ulong(0)
        if k.GetConsoleMode(handle, ctypes.byref(mode)):
            processed = bool(mode.value & _ENABLE_PROCESSED_INPUT)
        k.CloseHandle(handle)
    return (
        f"DIAG pid={os.getpid()} ppid={os.getppid()} "
        f"sigint={signal.getsignal(signal.SIGINT)!r} "
        f"console_window={k.GetConsoleWindow()} console_pids={list(pids)[:count]} "
        f"conin_processed_input={processed}"
    )


def install() -> None:
    real_write = os.write
    state = {"done": False}

    def write(fd: int, data: bytes) -> int:
        if fd == 1 and b"READY" in data and not state["done"]:
            state["done"] = True
            real_write(1, f"\n{diag_line()}\n".encode())
        return real_write(fd, data)

    os.write = write  # type: ignore[assignment]
