"""Positive control for the Windows Ctrl+C harness.

A plain Python child with the default SIGINT handler. It prints READY, sleeps
in short steps, and must end by KeyboardInterrupt when the console event
arrives. If it does not, the console path of the harness is broken. With the
argument "reset" the child first clears the inherited "ignore Ctrl+C" flag of
its process, which shows whether an ignoring ancestor causes a lost event.
"""

from __future__ import annotations

import ctypes
import os
import sys
import time

import console_diag

if sys.argv[1:] == ["reset"]:
    ctypes.WinDLL("kernel32", use_last_error=True).SetConsoleCtrlHandler(None, False)
console_diag.install()

try:
    os.write(1, b"\nREADY\n")
    while True:
        time.sleep(0.05)
except KeyboardInterrupt:
    os.write(1, b"\nKEYBOARD INTERRUPT\n")
    sys.exit(130)
