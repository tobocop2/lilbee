"""Install the llama.cpp pack the first time a model needs an engine and none is present."""

from __future__ import annotations

import logging
import threading
from pathlib import Path

from lilbee.catalog import runnable
from lilbee.catalog.download import RetryCallback
from lilbee.catalog.download_progress import ProgressCallback
from lilbee.core.client_text import ClientFacing
from lilbee.core.config import active_config
from lilbee.core.health_warnings import HealthWarning, WarningCode
from lilbee.core.remedy import engine_command
from lilbee.core.security import FileLockUnavailableError, file_lock
from lilbee.providers.fleet.engine_install import no_engine_for_computer
from lilbee.providers.fleet.engine_manifest import UnsupportedOsError, cell_key, host_cell
from lilbee.providers.fleet.engine_store import (
    ChecksumError,
    EngineConflictError,
    EngineDiskError,
    EngineInUseError,
    EngineStore,
    LicenceRefusedError,
    MissingPackError,
    PackUrlError,
    PinLock,
    UnsafeArchiveError,
    UnsupportedPlatformError,
    engines_root,
    fetch_frozen,
)
from lilbee.providers.fleet.engines.choice import pin_lock
from lilbee.providers.fleet.engines.host_gate import gpu_vendor_names
from lilbee.providers.fleet.engines.llama import (
    LLAMA,
    cuda_pack_gap,
    pack_backend,
    rocm_needs_libnuma,
)
from lilbee.providers.fleet.gpu_select import PCIVendorID
from lilbee.providers.fleet.host_caps import HostArch, HostCaps, HostOS
from lilbee.runtime.cancellation import CancelSignal

log = logging.getLogger(__name__)

_FIRST_USE_LOCK_S = 1800.0
_TOOL_SUFFIXES = ("", ".exe")
_VULKAN_LOADER_ADVICE = {
    HostOS.LINUX: "install the Vulkan loader (libvulkan1 or vulkan-loader)",
    HostOS.WINDOWS: "install or update the GPU driver, which provides the Vulkan loader",
}


class PackNotPublishedError(ClientFacing, Exception):
    """No pack of the llama.cpp engine is listed for this computer."""


class NoEngineForComputerError(PackNotPublishedError):
    """lilbee builds no engine for this computer; the message holds the way to use it."""


INSTALL_REFUSALS = (
    PackNotPublishedError,
    ChecksumError,
    EngineConflictError,
    EngineDiskError,
    EngineInUseError,
    FileLockUnavailableError,
    LicenceRefusedError,
    MissingPackError,
    PackUrlError,
    UnsafeArchiveError,
    UnsupportedOsError,
    UnsupportedPlatformError,
    OSError,
)
"""The errors that stop a pack install for a reason the user can act on."""


class RefusedInstalls:
    """The refusal of each first-use install this process made, so a lookup does not retry it."""

    def __init__(self) -> None:
        self._by_pack: dict[tuple[str, str, str], Exception] = {}

    def remember(self, key: tuple[str, str, str], refusal: Exception) -> None:
        """Keep *refusal* for *key*, except an in-use refusal, which ends when the holder stops."""
        if not isinstance(refusal, EngineInUseError):
            self._by_pack[key] = refusal

    def forget(self, key: tuple[str, str, str]) -> None:
        self._by_pack.pop(key, None)

    def raise_if_refused(self, key: tuple[str, str, str]) -> None:
        # A raise keeps the old traceback behind the new frames, so each lookup starts clean.
        if key in self._by_pack:
            raise self._by_pack[key].with_traceback(None)


_refusals = RefusedInstalls()


class _InstallWarnings:
    """The warning of the latest install, held until a search reports it to its user."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._held: HealthWarning | None = None

    def set(self, warning: HealthWarning | None) -> None:
        with self._lock:
            self._held = warning

    def take(self) -> list[HealthWarning]:
        with self._lock:
            held, self._held = self._held, None
        return [] if held is None else [held]


_install_warnings = _InstallWarnings()


def take_install_warnings() -> list[HealthWarning]:
    """The warnings the pack install raised since the last call; each is returned once."""
    return _install_warnings.take()


def _store() -> EngineStore:
    return EngineStore(engines_root(active_config().models_dir))


def pack_lock() -> tuple[PinLock, str]:
    """The lock of the llama.cpp pack for this computer, with its cell key.

    Raises ``PackNotPublishedError`` when the digest table has no row for the cell.
    """
    pin = LLAMA.pack_pin()
    if not pin["platforms"]:
        if (no_engine := no_engine_for_computer()) is not None:
            raise NoEngineForComputerError(no_engine)
        cell = cell_key(runnable.session_host(), pin["backend"]) or "this computer"
        raise PackNotPublishedError(
            f"The llama.cpp pack {pin['version']} for {cell} is not published yet."
        )
    lock = pin_lock(pin)
    cell = host_cell(lock, runnable.session_host())
    return lock.for_cell(cell), cell


def installed_tool(tool: str) -> Path | None:
    """The path of *tool* in the installed llama.cpp pack, or ``None``; never installs."""
    pin = LLAMA.pack_pin()
    pinned = (LLAMA.name.value, pin["version"], pin["backend"])
    for build in _store().installed():
        if (build.engine, build.version, build.backend) != pinned or build.binary is None:
            continue
        for suffix in _TOOL_SUFFIXES:
            found = build.binary.parent / f"{tool}{suffix}"
            if found.is_file():
                return found
    return None


def missing_library_warning() -> HealthWarning | None:
    """The warning for an AMD GPU that gets the CPU pack for lack of the NUMA library."""
    host = runnable.session_host()
    if pack_backend(host) != "cpu" or not rocm_needs_libnuma(host):
        return None
    fix = (
        "Install it with 'sudo apt install libnuma1' (or 'sudo dnf install numactl-libs'), "
        "then run " + engine_command(f"install {LLAMA.name}") + "."
    )
    # A display card can also use the Vulkan pack, and it has no loader here.
    if PCIVendorID.AMD in host.display_vendors:
        fix = fix + f" {_pack_advice(host).rstrip()}"
    return HealthWarning(
        code=WarningCode.GPU_NOT_SERVED,
        message=(
            "This computer has an AMD GPU that the llama.cpp ROCm build serves, but the NUMA "
            "library (libnuma) is missing. lilbee installs the CPU build."
        ),
        remedy=fix,
    )


def unserved_gpu_warning() -> HealthWarning | None:
    """The warning for a GPU the CPU pack cannot use, or ``None`` when there is none."""
    host = runnable.session_host()
    if pack_backend(host) != "cpu":
        return None
    gap = cuda_pack_gap(host)
    # With no NVIDIA card listed, the missing library of an AMD card is the better reason.
    if (not gap or not host.gpus) and (missing := missing_library_warning()):
        return missing
    names = gpu_vendor_names(host)
    if gap:
        # With no NVIDIA card listed, an AMD or Intel GPU can still get the Vulkan pack.
        vulkan = {PCIVendorID.AMD, PCIVendorID.INTEL} & set(host.display_vendors)
        other = not host.gpus and bool(vulkan)
        return HealthWarning(
            code=WarningCode.GPU_NOT_SERVED,
            message=gap,
            remedy=_pack_advice(host).strip() or None if other else None,
        )
    if names:
        return HealthWarning(
            code=WarningCode.GPU_NOT_SERVED,
            message=(
                f"This computer has an {names[0]} GPU, and no llama.cpp pack can use it here. "
                "lilbee installs the CPU build."
            ),
            remedy=(
                f"{_pack_advice(host)}To use your own build, set "
                "LILBEE_LLAMA_SERVER_PATH to your llama-server."
            ),
        )
    return None


def warn_if_gpu_unserved() -> None:
    """Log and hold a warning when the CPU pack installs on a computer with a GPU it cannot use.

    An NVIDIA card or driver below the CUDA pack gets its own warning; otherwise an AMD or
    Intel GPU does. The next search reports the held warning to its user. An install that
    leaves no GPU unserved clears a warning an earlier install held.
    """
    warning = unserved_gpu_warning()
    if warning is not None:
        log.warning("%s", warning.line)
    _install_warnings.set(warning)


def _pack_advice(host: HostCaps) -> str:
    """The sentence that tells *host* how to get the Vulkan pack; empty when none exists."""
    if host.arch == HostArch.X86_64 and host.os in _VULKAN_LOADER_ADVICE:
        return f"For the Vulkan build, {_VULKAN_LOADER_ADVICE[host.os]}. "
    return ""


def install_pack(
    archive: Path | None = None,
    *,
    on_progress: ProgressCallback | None = None,
    on_retry: RetryCallback | None = None,
    cancel: CancelSignal | None = None,
) -> PinLock:
    """Install the llama.cpp pack once; a second caller waits and finds it installed.

    The download runs under one lock per engine, so two first uses fetch the pack once.
    A pack copied into the packs folder by hand is used with no download. The warning for a
    GPU the CPU pack cannot use comes only with a download. *on_progress*
    hears the bytes, *on_retry* each failed attempt, and a set *cancel* ends the download.
    """
    lock, cell = pack_lock()
    store = _store()

    def download(pin: PinLock, scratch: Path) -> Path:
        warn_if_gpu_unserved()
        return fetch_frozen(
            pin,
            cell,
            dest=scratch,
            on_progress=on_progress,
            on_retry=on_retry,
            cancel=cancel,
        )

    with file_lock(store.root / ".locks" / f"first-use-{lock.engine}", _FIRST_USE_LOCK_S):
        if archive is not None:
            store.install_from_archive(lock, archive)
        else:
            store.ensure(lock, download)
    _refusals.forget((str(store.root), lock.version, cell))
    return lock


def _pack_key() -> tuple[str, str, str]:
    """The key of this computer's pack in the remembered refusals."""
    lock, cell = pack_lock()
    return (str(_store().root), lock.version, cell)


def known_tool(tool: str) -> Path | None:
    """The path of *tool* in the installed pack, or ``None``; never installs.

    Raises the refusal of a first-use install this process remembers for the pack.
    """
    found = installed_tool(tool)
    if found is None:
        _refusals.raise_if_refused(_pack_key())
    return found


def first_use_tool(tool: str) -> Path | None:
    """The path of *tool* from the pack, installing the pack when it is absent.

    Raises ``PackNotPublishedError`` or a store refusal when the pack cannot be installed.
    A refused install is remembered for the rest of the process: each later lookup raises
    the same refusal and fetches nothing. ``install_pack`` always tries again.
    """
    found = known_tool(tool)
    if found is not None:
        return found
    key = _pack_key()
    try:
        install_pack()
    except INSTALL_REFUSALS as exc:
        _refusals.remember(key, exc)
        raise
    _install_helpers()
    return installed_tool(tool)


def _install_helpers() -> None:
    """Install llama-swap and gguf-parser beside the pack; a refusal waits for their lookup."""
    # circular: tool_install -> first_use via RefusedInstalls
    from lilbee.providers.fleet import tool_install

    for tool in tool_install.TOOLS:
        try:
            tool_install.tool_on_first_use(tool)
        except tool_install.TOOL_REFUSALS as exc:
            log.warning("%s was not installed: %s", tool.value, exc)
