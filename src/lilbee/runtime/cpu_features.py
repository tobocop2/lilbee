"""Whether this x86-64 CPU has AVX2, as the operating system reports it."""

from __future__ import annotations

import ctypes
import platform
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

_X86_64_MACHINES = frozenset({"x86_64", "AMD64"})
_PROC_CPUINFO = Path("/proc/cpuinfo")
_FLAGS_KEY = "flags"
_AVX2_FLAG = "avx2"
_MACOS_SYSCTL = "/usr/sbin/sysctl"
_MACOS_AVX2_KEY = "hw.optional.avx2_0"
_MACOS_TRUE = "1"
_MACOS_FALSE = "0"
_SYSCTL_TIMEOUT_S = 5
# Feature numbers of IsProcessorFeaturePresent (winnt.h PF_AVX_/PF_AVX2_INSTRUCTIONS_AVAILABLE).
_WINDOWS_AVX = 39
_WINDOWS_AVX2 = 40


def _linux_avx2() -> bool | None:
    """Whether the first ``flags`` line of /proc/cpuinfo lists avx2; ``None`` without one."""
    try:
        with _PROC_CPUINFO.open(encoding="utf-8", errors="replace") as lines:
            for line in lines:
                key, _, value = line.partition(":")
                if key.strip() == _FLAGS_KEY:
                    return _AVX2_FLAG in value.split()
    except OSError:
        return None
    return None


def _macos_avx2() -> bool | None:
    """The kernel's ``hw.optional.avx2_0`` answer; ``None`` when sysctl gives no 0 or 1."""
    try:
        done = subprocess.run(  # noqa: S603 - argv is the system sysctl and a literal key
            [_MACOS_SYSCTL, "-n", _MACOS_AVX2_KEY],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=_SYSCTL_TIMEOUT_S,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    answer = done.stdout.strip()
    if done.returncode != 0 or answer not in (_MACOS_TRUE, _MACOS_FALSE):
        return None
    return answer == _MACOS_TRUE


def _windows_avx2() -> bool | None:
    """The kernel32 answer; ``None`` when Windows reports neither AVX nor AVX2.

    Windows before 10 version 2004 answers no to both feature numbers, so only an AVX CPU
    without AVX2 reads as absent.
    """
    if sys.platform != "win32":
        return None
    try:
        kernel32 = ctypes.WinDLL("kernel32")
    except (OSError, AttributeError):
        return None
    if kernel32.IsProcessorFeaturePresent(_WINDOWS_AVX2):
        return True
    if kernel32.IsProcessorFeaturePresent(_WINDOWS_AVX):
        return False
    return None


def avx2_present() -> bool | None:
    """Whether this x86-64 CPU has AVX2; ``None`` off x86-64 or when the OS does not say."""
    if platform.machine() not in _X86_64_MACHINES:
        return None
    probes: dict[str, Callable[[], bool | None]] = {
        "win32": _windows_avx2,
        "darwin": _macos_avx2,
    }
    return probes.get(sys.platform, _linux_avx2)()
