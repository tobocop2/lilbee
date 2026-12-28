"""Inspect the engine binary's linked runtimes and its device probe's output."""

from __future__ import annotations

import platform
import re
import shutil
import subprocess
from pathlib import Path

from lilbee.providers.fleet.redact import redact_output

_LDD_TIMEOUT_S = 10
# Substrings that mark a device-init failure in the probe output. The HIP
# backend is compiled from ggml-cuda, so its error lines also say "cuda".
_ERROR_MARKERS = ("error", "fail", "no cuda")
# How much of the probe output to quote when no specific error line is found.
_DIAGNOSTIC_TAIL_CHARS = 300
_NOT_FOUND = re.compile(r"^\s*(\S+) => not found$", re.MULTILINE)
# The package that holds a library, by distribution family: only pairs that are certain.
_LIBRARY_PACKAGES = {
    "arch": {
        "libxml2.so.2": "libxml2-legacy",
        "libssl.so.3": "openssl-3",
        "libcrypto.so.3": "openssl-3",
        "libdrm.so.2": "libdrm",
    }
}
_PACKAGE_INSTALL = {"arch": "sudo pacman -S"}


def ldd_output(binary: Path, env: dict[str, str]) -> str | None:
    """``ldd`` stdout for *binary* under *env*; None when ldd can't run on it."""
    ldd = shutil.which("ldd")
    if ldd is None:
        return None
    try:
        proc = subprocess.run(  # noqa: S603 - ldd path and the resolved binary
            [ldd, str(binary)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=_LDD_TIMEOUT_S,
            env=env,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        # Not an ELF, a static binary, or a timeout: nothing to inspect.
        return None
    return proc.stdout


def links_any(binary: Path, env: dict[str, str], sonames: tuple[str, ...]) -> bool:
    """True when *binary* lists any of *sonames*, resolved or not."""
    out = ldd_output(binary, env)
    if out is None:
        return False
    return any(soname in out for soname in sonames)


def missing_libraries(binary: Path, env: dict[str, str]) -> list[str]:
    """The shared libraries the loader cannot find for *binary*; empty when ldd cannot say."""
    return list(dict.fromkeys(_NOT_FOUND.findall(ldd_output(binary, env) or "")))


def _distribution_families() -> list[str]:
    try:
        release = platform.freedesktop_os_release()
    except OSError:
        return []
    return [release.get("ID", ""), *release.get("ID_LIKE", "").split()]


def library_package_step(libraries: list[str]) -> str:
    """The sentence that names the packages of this system for *libraries*; empty if unknown."""
    for family in _distribution_families():
        packages = _LIBRARY_PACKAGES.get(family, {})
        found = list(dict.fromkeys(packages[name] for name in libraries if name in packages))
        if found:
            noun = "package" if len(found) == 1 else "packages"
            command = f"{_PACKAGE_INSTALL[family]} {' '.join(found)}"
            return f" Install the {noun} {', '.join(found)} ({command})."
    return ""


def dir_entries(directory: Path) -> list[Path]:
    """Entries of *directory*, empty when it cannot be read."""
    try:
        return list(directory.iterdir())
    except OSError:
        return []


def ships_file(directory: Path, pattern: re.Pattern[str]) -> bool:
    """True when a file name in *directory* matches *pattern* whole."""
    return any(pattern.fullmatch(entry.name) for entry in dir_entries(directory))


def device_probe_diagnostic(probe_output: str) -> str:
    """The probe's device-init error line or output tail, with credentials hidden."""
    out = redact_output(probe_output.strip())
    for line in out.splitlines():
        lowered = line.lower()
        if "cuda" in lowered and any(marker in lowered for marker in _ERROR_MARKERS):
            return line.strip()
    return out[-_DIAGNOSTIC_TAIL_CHARS:] if out else "(the engine's device probe printed nothing)"
