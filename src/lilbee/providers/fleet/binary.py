"""Resolve the bundled engine binaries (llama-server, llama-swap, gguf-parser)."""

from __future__ import annotations

import functools
import hashlib
import logging
import re
import shutil
import subprocess
import threading
import time
from collections.abc import Callable
from enum import StrEnum
from importlib.metadata import version as _pkg_version
from pathlib import Path

from cachetools import TTLCache

from lilbee.catalog.download import refused_by_offline_mode
from lilbee.core.client_text import for_client, recorded
from lilbee.providers.base import ProviderError, ProviderErrorKind
from lilbee.providers.fleet.engine_install import engine_install_hint

log = logging.getLogger(__name__)

# --help exits from arg parsing, before any backend or model load, so this is
# generous; a binary that cannot even print usage in this time is not one the
# fleet should silently trust either way.
_HELP_PROBE_TIMEOUT_S = 15.0
# A cold disk or a GPU runtime start can make the first probe slow. A minute is long
# enough that a slow engine does not pay the probe time on every call, and short enough
# that the next launch after the engine warms up probes again.
_HELP_TIMEOUT_MEMORY_S = 60.0
# llama-swap prints its release on this flag, as "version: v272 (802f1c4), built at ...".
_ROUTER_VERSION_FLAG = "--version"
_ROUTER_VERSION_LINE = re.compile(r"^version: v?(\d+)\b", re.MULTILINE)
# What binary_signature returns for a path it cannot stat.
_UNSTATABLE = "unstatable"


class EngineSource(StrEnum):
    """Where the llama-server of a launch comes from."""

    OVERRIDE = "override"
    WHEEL = "wheel"
    PATH = "path"
    PACK = "pack"


class EngineTool(StrEnum):
    """A bundled engine executable resolved from the ``lilbee-engine-llama-cpp`` wheel."""

    LLAMA_SERVER = "llama-server"
    LLAMA_SWAP = "llama-swap"
    GGUF_PARSER = "gguf-parser"


_FIX_SERVER_PATH = "Correct or clear it."

_BUNDLED_ACCESSORS = {
    EngineTool.LLAMA_SERVER: "get_llama_server_path",
    EngineTool.LLAMA_SWAP: "get_llama_swap_path",
    EngineTool.GGUF_PARSER: "get_gguf_parser_path",
}


def _bundled_tool(tool: EngineTool) -> Path | None:
    """Path to *tool* from the ``lilbee-engine-llama-cpp`` wheel, or ``None`` if absent."""
    try:
        import lilbee_engine_llama_cpp
    except ImportError:
        return None
    accessor = getattr(lilbee_engine_llama_cpp, _BUNDLED_ACCESSORS[tool], None)
    if accessor is None:  # a wheel that predates this tool lacks the accessor
        return None
    path = Path(accessor())
    return path if path.is_file() else None


def engine_pin() -> str:
    """Identity of the engine this lilbee would spawn; sharing keys on it.

    Two dimensions must match for two processes to share one engine: the engine
    BUILD (a configured ``LILBEE_LLAMA_SERVER_PATH`` is its own identity so a
    bring-your-own engine never silently shares with a bundled one) and the
    revision of the llama-swap config the engine runs under. A process whose pin
    differs has ``contract_matches`` refuse the bind and overflows to its own
    engine. The settings a launch bakes in are matched per launch instead
    (``InstanceLaunch.settings``). Total: never raises, because it runs on every
    state write.
    """
    # circular: swap_config -> binary via readback.engine_help
    from lilbee.providers.fleet.swap_config import SWAP_CONFIG_REVISION

    return f"{engine_build_id()}|swap-config={SWAP_CONFIG_REVISION}"


def engine_build_id() -> str:
    """The identity of the llama-server ``resolve_engine_tool`` returns, or unpinned.

    The order is the launch order: configured path, wheel pin (only for a wheel
    that carries a llama-server file), the installed pack, PATH.

    A BYO (``custom:``) or PATH-resolved (``path:``) binary is identified by its
    location AND a cheap build fingerprint (size, mtime, inode, ctime), so replacing the binary
    in place (a brew upgrade, a re-download) changes the pin and never binds a new
    process to an engine spawned from the old build. The bundled wheel needs no
    fingerprint: its pin already encodes the build.
    """
    from lilbee.core.config import active_config

    custom_path = active_config().llama_server_path
    if custom_path:
        return f"custom:{custom_path}@{binary_signature(Path(custom_path))}"
    if _bundled_tool(EngineTool.LLAMA_SERVER) is not None:
        pin = wheel_engine_pin()
        return f"wheel:{_engine_wheel_version()}" if pin is None else pin
    packed = _installed_pack_tool(EngineTool.LLAMA_SERVER)
    if packed is not None:
        return f"pack:{packed}@{binary_signature(packed)}"
    found = shutil.which(EngineTool.LLAMA_SERVER.value)
    if found is not None:
        return f"path:{found}@{binary_signature(Path(found))}"
    return "unpinned"


def _installed_pack_tool(tool: EngineTool) -> Path | None:
    """*tool* from the installed pack, or ``None``; total, as the pin runs on each state write."""
    # circular: first_use -> engines.llama -> binary
    from lilbee.providers.fleet import first_use

    try:
        return first_use.installed_tool(tool.value)
    except (OSError, ValueError):
        return None


def _engine_wheel_version() -> str:
    """The engine wheel's version, or a marker when it has no distribution metadata.

    ``lilbee_engine_llama_cpp`` can be importable with nothing to look up: an extracted
    wheel on sys.path, a vendored copy, or a distribution registered under a name
    that does not normalize to ``lilbee-engine-llama-cpp``. Since this feeds the pin, and
    the pin is computed on every state write, a missing version degrades to a
    marker rather than raising out of ``engine_pin``.
    """
    from importlib.metadata import PackageNotFoundError

    try:
        return _pkg_version("lilbee-engine-llama-cpp")
    except PackageNotFoundError:
        return "unknown"


def binary_signature(path: Path) -> str:
    """A cheap build fingerprint of the binary at *path*: size, mtime, inode and ctime.

    A replacement changes some of these, so the pin stops matching the old build. Tar
    extraction and OCI layers restore whole-second mtimes, so two builds of equal size
    can share size and mtime; the inode tells a swapped file apart, and the change time,
    which no caller can set, tells an in-place rewrite apart. On Windows the ctime is the
    creation time, so only a swapped file (new inode) is told apart there.
    Best-effort and total (engine_pin runs on every state write): an unstatable
    path degrades to a fixed marker rather than raising.
    """
    try:
        st = path.stat()
    except OSError:
        return _UNSTATABLE
    return f"{st.st_size}-{st.st_mtime_ns}-{st.st_ino}-{st.st_ctime_ns}"


def engine_binary_identity(binary: Path) -> str:
    """Identity of the engine file at *binary*: its location and a digest of its bytes.

    The file rather than the wheel, because a stub wheel can carry the version of
    the real one; only the bytes that answered a probe identify what answered it.
    The bytes rather than the stat fields ``engine_pin`` matches on: an upgrade
    rewrites the file in place, the rewrite keeps the inode, and a build of the
    same size written inside one mtime tick moves no stat field at all, so
    metadata can repeat across a real engine change. ``llama-server`` is a
    launcher of a few tens of kilobytes that loads the backend libraries at run
    time, and this is read once per planning pass, so the digest costs far less
    than the device probe it decides to re-run.
    """
    try:
        with binary.open("rb") as handle:
            return f"{binary}@{hashlib.file_digest(handle, 'sha256').hexdigest()}"
    except OSError:
        return f"{binary}@unreadable"


def resolve_engine_tool(tool: EngineTool) -> Path:
    """Resolve *tool*; llama-server: configured path, bundled wheel, llama.cpp pack, then PATH.

    The pack installs on first use, and a llama-server on PATH serves only when the pack is
    absent and cannot install.

    A helper (llama-swap, gguf-parser) resolves from the bundled wheel, the installed pinned
    download, then PATH. When none has it, the pinned release downloads on first use. The copy
    in an installed llama.cpp pack never stands in. A tool from PATH is used with a warning.
    Only llama-server honors ``LILBEE_LLAMA_SERVER_PATH`` (an explicit setting beats the
    bundled wheel).
    """
    if tool is not EngineTool.LLAMA_SERVER:
        return _resolve_helper(tool)
    resolved = _find_llama_server(_first_use_server)
    if resolved is not None:
        return resolved[1]
    # Only llama-server carries NOT_FOUND: it marks the engine-less host that
    # legitimately serves nothing.
    raise for_client(
        ProviderError(
            f"{tool.value} binary not found. " + engine_install_hint(),
            kind=ProviderErrorKind.NOT_FOUND,
        )
    )


def _resolve_helper(tool: EngineTool) -> Path:
    """llama-swap or gguf-parser: bundled wheel, installed download, PATH, first use.

    A missing helper takes the kind ``UNKNOWN``, so the sizing fallback does not report it
    as a model that is not installed.
    """
    present = present_helper(tool)
    return present if present is not None else _download_on_first_use(tool)


def present_helper(tool: EngineTool) -> Path | None:
    """llama-swap or gguf-parser as this computer has it now, or None; never installs."""
    bundled = _bundled_tool(tool)
    if bundled is not None:
        return bundled
    installed = installed_download(tool)
    if installed is not None:
        return installed
    found = shutil.which(tool.value)
    if found is None:
        return None
    _warn_path_tool(tool, found)
    return Path(found)


@functools.cache
def _warn_path_tool(tool: EngineTool, found: str) -> None:
    """Log once per file that a tool on PATH stands in for the pinned download."""
    # circular: tool_install -> binary
    from lilbee.providers.fleet.tool_install import TOOLS

    log.warning(
        "lilbee runs %s from PATH (%s), not its pinned %s.",
        tool.value,
        found,
        TOOLS[tool].version,
    )


def _configured_server() -> Path | None:
    """The set llama-server, or None when none is set; raises when the path cannot serve."""
    from lilbee.core.config import active_config

    if not active_config().llama_server_path:
        return None
    configured = Path(active_config().llama_server_path)
    try:
        is_file = configured.is_file()
    except OSError as exc:
        raise for_client(
            ProviderError(
                f"LILBEE_LLAMA_SERVER_PATH cannot be read: {configured} ({exc.strerror}). "
                + _FIX_SERVER_PATH
            ),
            f"LILBEE_LLAMA_SERVER_PATH cannot be read. {_FIX_SERVER_PATH}",
        ) from exc
    if not is_file:
        raise for_client(
            ProviderError(
                f"LILBEE_LLAMA_SERVER_PATH is not a file: {configured}. {_FIX_SERVER_PATH}"
            ),
            f"LILBEE_LLAMA_SERVER_PATH is not a file. {_FIX_SERVER_PATH}",
        )
    return configured


def wheel_supplies_server() -> bool:
    """True when the engine wheel holds a llama-server."""
    return _bundled_tool(EngineTool.LLAMA_SERVER) is not None


def packs_supply_server() -> bool:
    """True when no set path and no engine wheel supplies llama-server, so a pack can."""
    from lilbee.core.config import active_config

    set_path = active_config().llama_server_path
    return not set_path and not wheel_supplies_server()


def configured_server_refusal() -> str | None:
    """Why the set llama-server cannot serve; None when it can or none is set."""
    try:
        _configured_server()
    except ProviderError as exc:
        return recorded(exc)
    return None


def _find_llama_server(
    pack: Callable[[EngineTool], Path | None],
) -> tuple[EngineSource, Path] | None:
    """The llama-server in launch order: configured file, wheel, *pack*'s answer, then PATH.

    A configured path that cannot serve raises ``ProviderError``. A refusal from *pack*
    raises only when PATH has no llama-server.
    """
    configured = _configured_server()
    if configured is not None:
        return EngineSource.OVERRIDE, configured
    bundled = _bundled_tool(EngineTool.LLAMA_SERVER)
    if bundled is not None:
        return EngineSource.WHEEL, bundled
    refusal: ProviderError | None = None
    try:
        packed = pack(EngineTool.LLAMA_SERVER)
    except ProviderError as exc:
        packed, refusal = None, exc
    if packed is not None:
        return EngineSource.PACK, packed
    found = shutil.which(EngineTool.LLAMA_SERVER.value)
    if found is None:
        if refusal is not None:
            raise refusal
        return None
    if refusal is not None:
        _warn_path_fallback(found, str(refusal.__cause__))
    return EngineSource.PATH, Path(found)


@functools.cache
def _warn_path_fallback(found: str, reason: str) -> None:
    """Log once per cause that the PATH server stands in for a pack that did not install."""
    log.warning(
        "lilbee runs %s from PATH because the llama.cpp pack could not be installed: %s",
        found,
        reason,
    )


def installed_llama_server() -> Path:
    """The llama-server a launch finds with no install; raises ENGINE_MISSING when there is none.

    A launch itself raises NOT_FOUND for the same absence, the kind planning reads as "serve
    nothing". This lookup serves error text, so it carries the kind that answers 503.
    """
    resolved = _find_llama_server(_known_pack_tool)
    if resolved is None:
        raise for_client(
            ProviderError(
                "llama-server binary not found. " + engine_install_hint(),
                kind=ProviderErrorKind.ENGINE_MISSING,
            )
        )
    return resolved[1]


def llama_server_ready() -> bool:
    """True when a launch finds a llama-server with no install; a bad configured path is not."""
    return llama_server_source() is not None


def llama_server_source() -> tuple[EngineSource, Path] | None:
    """The llama-server a launch finds with no install, and where it comes from."""
    try:
        return _find_llama_server(_installed_pack_tool)
    except ProviderError:
        return None


def wheel_engine_pin() -> str | None:
    """The pin string of the bundled engine wheel, or None when it has no accessor."""
    import lilbee_engine_llama_cpp

    try:
        return str(lilbee_engine_llama_cpp.get_engine_pin())
    except AttributeError:  # pre-pin wheels lack the accessor
        return None


def _known_pack_tool(tool: EngineTool) -> Path | None:
    """*tool* from the installed pack; raises naming an install this process saw refused."""
    # circular: first_use -> engines.llama -> binary
    from lilbee.providers.fleet import first_use

    try:
        return first_use.known_tool(tool.value)
    except first_use.INSTALL_REFUSALS as exc:
        raise _refused(tool, exc) from exc


def _refused(tool: EngineTool, exc: Exception) -> ProviderError:
    """The error for a *tool* whose install was refused with *exc*."""
    kind = (
        ProviderErrorKind.NOT_FOUND
        if tool is EngineTool.LLAMA_SERVER
        else ProviderErrorKind.UNKNOWN
    )
    # circular: first_use -> engines.llama -> binary
    from lilbee.providers.fleet.first_use import NoEngineForComputerError

    # Each of these refusals has the way out in its own text.
    complete = refused_by_offline_mode(exc) or isinstance(exc, NoEngineForComputerError)
    advice = "" if complete else " " + engine_install_hint()
    message = f"{tool.value} binary not found. " + str(exc) + advice
    return for_client(ProviderError(message, kind=kind))


def installed_download(tool: EngineTool) -> Path | None:
    """The installed download of *tool*, or ``None``; total, so a lookup never fails on it."""
    # circular: tool_install -> binary
    from lilbee.providers.fleet import tool_install

    try:
        return tool_install.installed_tool(tool)
    except (OSError, ValueError):
        return None


def _first_use_server(tool: EngineTool) -> Path | None:
    """llama-server from the llama.cpp pack, installed on first use; raises if it cannot.

    Nothing is installed when the release is not published, or when the install fails: the
    error names the fix, and carries the kind of a missing engine.
    """
    # circular: first_use -> engines.llama -> binary
    from lilbee.providers.fleet import first_use

    try:
        return first_use.first_use_tool(tool.value)
    except first_use.INSTALL_REFUSALS as exc:
        raise _refused(tool, exc) from exc


def _download_on_first_use(tool: EngineTool) -> Path:
    """The pinned download of *tool*, installed now; raises if it cannot be."""
    # circular: tool_install -> binary
    from lilbee.providers.fleet import tool_install

    try:
        return tool_install.tool_on_first_use(tool)
    except tool_install.TOOL_REFUSALS as exc:
        raise _refused(tool, exc) from exc


def resolve_llama_server() -> Path:
    """Resolve the ``llama-server`` executable."""
    return resolve_engine_tool(EngineTool.LLAMA_SERVER)


def resolve_llama_swap() -> Path:
    """Resolve the ``llama-swap`` executable."""
    return resolve_engine_tool(EngineTool.LLAMA_SWAP)


def router_release(router: Path) -> int | None:
    """The release number the llama-swap at *router* reports, or None when it has none.

    A release build prints its tag (``version: v272 (802f1c4), built at ...``). A
    ``go build`` from source, as ``go install`` makes, prints ``version: 0``, so it has no
    number to compare. A router that does not answer
    the probe has no number either; its own start then reports what is wrong with it.
    The probe runs once per router file: a changed fingerprint reads again, and a file
    that cannot be statted is read each time.
    """
    signature = binary_signature(router)
    if signature == _UNSTATABLE:
        return _probe_router_release(router)
    return _router_release_of(router, signature)


@functools.lru_cache(maxsize=8)
def _router_release_of(router: Path, _signature: str) -> int | None:
    """:func:`_probe_router_release`, kept per router file; a changed fingerprint reads again."""
    return _probe_router_release(router)


def _probe_router_release(router: Path) -> int | None:
    """Run the router's version probe once."""
    try:
        probe = subprocess.run(  # noqa: S603 - argv is the resolved router binary and a literal
            [str(router), _ROUTER_VERSION_FLAG],
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            timeout=_HELP_PROBE_TIMEOUT_S,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    match = _ROUTER_VERSION_LINE.search(probe.stdout)
    if match is None:
        return None
    return int(match.group(1)) or None


def resolve_gguf_parser() -> Path:
    """Resolve the ``gguf-parser`` executable."""
    return resolve_engine_tool(EngineTool.GGUF_PARSER)


def llama_server_runtime_env(binary: Path) -> dict[str, str]:
    """Extra environment for the spawned ``llama-server`` *binary*.

    The bundled wheel ships its own ggml/llama/mtmd next to the binary with a baked
    rpath (``@loader_path`` on macOS, ``$ORIGIN`` on Linux), but a CUDA build also
    links the CUDA 12 runtime, which driver-only GPU images omit. On Linux this
    adds any installed CUDA-runtime wheel libs to ``LD_LIBRARY_PATH`` for a CUDA build
    only, by the same rule the device probe uses; elsewhere it is empty.
    """
    from lilbee.providers.fleet.cuda_runtime import cuda_runtime_env

    return cuda_runtime_env(binary)


class _NoHelpTextError(Exception):
    """The binary printed no ``--help`` text, so nothing is cached for it."""


class _HelpTimedOutError(Exception):
    """The binary did not print ``--help`` text in time."""


class _TimeoutMemory:
    """The binaries whose ``--help`` probe timed out lately; each is forgotten after *ttl_s*."""

    def __init__(self, ttl_s: float) -> None:
        self.clock: Callable[[], float] = time.monotonic
        self._seen: TTLCache[Path, None] = TTLCache(
            maxsize=8, ttl=ttl_s, timer=lambda: self.clock()
        )
        self._lock = threading.Lock()

    def holds(self, binary: Path) -> bool:
        with self._lock:
            return binary in self._seen

    def add(self, binary: Path) -> None:
        with self._lock:
            self._seen[binary] = None

    def clear(self) -> None:
        with self._lock:
            self._seen.clear()


_help_timeouts = _TimeoutMemory(_HELP_TIMEOUT_MEMORY_S)


def engine_help(binary: Path) -> str:
    """The usage text *binary* prints for ``--help``, stdout then stderr, read once per path.

    Empty when the binary cannot run, cannot answer in time or prints nothing. A
    timeout is remembered for ``_HELP_TIMEOUT_MEMORY_S``, so a slow binary does not cost
    the probe time on every call; any other empty result is not cached, so the next
    call reads again. The optional flags are all written meanwhile, since no help text
    proves them missing.
    """
    if _help_timeouts.holds(binary):
        return ""
    try:
        return _read_help(binary)
    except _HelpTimedOutError:
        _help_timeouts.add(binary)
        return ""
    except _NoHelpTextError:
        return ""


@functools.lru_cache(maxsize=8)
def _read_help(binary: Path) -> str:
    """The ``--help`` text of *binary*, cached per path; raises when a retry may succeed."""
    from lilbee.providers.fleet.gpu_env import engine_environ

    try:
        done = subprocess.run(  # noqa: S603 - argv is the resolved engine binary and a literal
            [str(binary), "--help"],
            env=engine_environ(),
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            timeout=_HELP_PROBE_TIMEOUT_S,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise _HelpTimedOutError from exc
    except (OSError, subprocess.SubprocessError) as exc:
        raise _NoHelpTextError from exc
    text = f"{done.stdout}\n{done.stderr}"
    if not text.strip():
        raise _NoHelpTextError
    return text


# Option lines start at the margin or a few columns in; wrapped descriptions start further right.
_MAX_OPTION_INDENT = 12


def help_lists_option(help_text: str, flag: str) -> bool:
    """Whether an option line of *help_text* names *flag*.

    An option line starts with ``-`` within the first few columns and names its flags
    up to the first word that is not one, so a flag quoted in a description does not
    count. A flag written ``--name(s)`` names both ``--name`` and ``--names``.
    """
    for line in help_text.splitlines():
        text = line.lstrip()
        if not text.startswith("-") or len(line) - len(text) > _MAX_OPTION_INDENT:
            continue
        for token in text.split():
            if not token.startswith("-"):
                break
            name = token.rstrip(",")
            if flag in (name.replace("(s)", ""), name.replace("(s)", "s")):
                return True
    return False


def help_option_block(help_text: str, flag: str) -> str:
    """The option line of *flag* and the wrapped lines under it; empty when none lists it."""
    block: list[str] = []
    for line in help_text.splitlines():
        text = line.lstrip()
        is_option = text.startswith("-") and len(line) - len(text) <= _MAX_OPTION_INDENT
        if is_option:
            if block:
                break
            if help_lists_option(line, flag):
                block.append(text)
        elif block:
            block.append(text)
    return "\n".join(block)


def help_lists_value(help_text: str, flag: str, value: str) -> bool:
    """Whether the option block of *flag* names *value* as a word of its own."""
    block = help_option_block(help_text, flag)
    return re.search(rf"(?<![\w-]){re.escape(value)}(?![\w-])", block) is not None
