"""Stop the process on a CPU that the installed lancedb build cannot run on."""

from __future__ import annotations

import importlib.metadata

from packaging.version import InvalidVersion, Version

from lilbee.runtime import cpu_features

AVX2_MISSING = (
    "Error: this CPU lacks AVX2, which this lilbee build needs. Intel CPUs from 2013 "
    "(Haswell) and AMD CPUs from 2017 (Zen) have it. The lilbee-compat build runs on older "
    "x86-64 CPUs: https://github.com/tobocop2/lilbee/blob/main/docs/install.md#older-cpus-pre-avx2"
)
_DISTRIBUTION = "lancedb"
# The pre-AVX2 lancedb build carries this PEP 440 local label, as in 0.40.0+compat.
_COMPAT_LABEL = "compat"


def _lancedb_needs_avx2() -> bool:
    """False for the compat build, and when the installed version cannot be read."""
    try:
        version = Version(importlib.metadata.version(_DISTRIBUTION))
    except (importlib.metadata.PackageNotFoundError, InvalidVersion):
        return False
    return _COMPAT_LABEL not in (version.local or "").split(".")


def require_supported_cpu() -> None:
    """Exit with a plain message when this CPU lacks AVX2 and lancedb needs it."""
    if cpu_features.avx2_present() is False and _lancedb_needs_avx2():
        raise SystemExit(AVX2_MISSING)
