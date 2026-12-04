"""Send one console Ctrl+C event to the console of a process (Windows only).

Usage: python send_ctrl_c.py <pid>

The helper leaves its own console, attaches to the console of <pid>, ignores
the event itself, and sends CTRL_C_EVENT to every process on that console.
That is what a Ctrl+C key press at a terminal does. It exits 0 when the event
was sent and 2 when a console call failed.
"""

from __future__ import annotations

import ctypes
import sys
import time

CTRL_C_EVENT = 0
_SETTLE_S = 0.5


def main(pid: int) -> int:
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.FreeConsole()
    if not kernel32.AttachConsole(pid):
        print(f"AttachConsole({pid}) failed: {ctypes.get_last_error()}", flush=True)
        return 2
    try:
        if not kernel32.SetConsoleCtrlHandler(None, True):
            print(f"SetConsoleCtrlHandler failed: {ctypes.get_last_error()}", flush=True)
            return 2
        if not kernel32.GenerateConsoleCtrlEvent(CTRL_C_EVENT, 0):
            print(f"GenerateConsoleCtrlEvent failed: {ctypes.get_last_error()}", flush=True)
            return 2
        time.sleep(_SETTLE_S)
    finally:
        kernel32.FreeConsole()
    print(f"CTRL_C_EVENT sent to the console of {pid}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(int(sys.argv[1])))
