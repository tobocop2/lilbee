"""Playwright headless Chromium shell detection and install."""

from __future__ import annotations

import asyncio
import contextlib
import os
import re
import shlex
import sys
from pathlib import Path

from filelock import FileLock
from filelock import Timeout as FileLockTimeout

from lilbee._frozen import is_frozen
from lilbee.core.client_text import client_text, for_client
from lilbee.runtime.progress import (
    DetailedProgressCallback,
    EventType,
    SetupDoneEvent,
    SetupProgressEvent,
    SetupStartEvent,
)


class CrawlerBrowserError(RuntimeError):
    """A browser-mode crawl cannot start its browser."""


class ChromiumMissingError(CrawlerBrowserError):
    """The headless Chromium shell a browser-mode crawl launches is not on disk."""


class CrawlEngineRefusedError(RuntimeError):
    """crawlberg refuses to build the engine for a crawl."""


class CrawlerBackendError(RuntimeError):
    """The ``crawler`` extra was never installed."""


_CHROMIUM_COMPONENT = "chromium"
# PLAYWRIGHT_BROWSERS_PATH value that selects the browser folder inside the Playwright package.
_BUNDLED_BROWSERS_VALUE = "0"
_BUNDLED_BROWSERS_DIR = ".local-browsers"
# Playwright's name for the headless shell in browsers.json, and its cache directory prefix.
_HEADLESS_SHELL_BROWSER = "chromium-headless-shell"
_HEADLESS_SHELL_DIR_PREFIX = "chromium_headless_shell-"
# The file Playwright writes into a browser directory once its install has finished.
_INSTALL_COMPLETE_MARKER = "INSTALLATION_COMPLETE"
# File names Playwright gives the headless shell executable on each platform.
_HEADLESS_SHELL_NAMES = frozenset(
    {"chrome-headless-shell", "chrome-headless-shell.exe", "headless_shell"}
)

# A Chromium unpack runs into the minutes on a slow link, so a caller queued
# behind one waits well past any normal request timeout before giving up.
_BOOTSTRAP_LOCK_TIMEOUT_S = 900.0
# Rough size estimate for the Chromium download; Playwright bundles vary
# slightly per platform but this gives the UI a decent denominator before
# 'Total bytes' parses out of stdout.
_CHROMIUM_ESTIMATE_MB = 180
_CHROMIUM_SIZE_ESTIMATE_BYTES = _CHROMIUM_ESTIMATE_MB * 1024 * 1024

# Unit -> bytes scale for Playwright stdout progress lines.
_BYTE_UNIT_SCALE: dict[str, int] = {
    "b": 1,
    "kb": 1024,
    "kib": 1024,
    "mb": 1024 * 1024,
    "mib": 1024 * 1024,
}

# Playwright 1.58 prints lines like
# ``|■■■■■■■■                                  |  10% of 162.3 MiB`` during
# the chromium download. The percent comes first, then "of <total> <unit>".
_PROGRESS_LINE_RE = re.compile(
    r"(\d+)\s*%\s*of\s*(\d+(?:\.\d+)?)\s*(MiB|Mb|MB|KiB|KB|B)",
    re.IGNORECASE,
)


def _bundled_browsers_path() -> Path | None:
    """The browser folder next to the Playwright driver's CLI, or None if Playwright is absent."""
    try:
        from playwright._impl._driver import compute_driver_executable
    except ImportError:
        return None
    _node, driver_cli = compute_driver_executable()
    return Path(driver_cli).parent / _BUNDLED_BROWSERS_DIR


def _default_browsers_path() -> Path:
    """The folder Playwright uses when PLAYWRIGHT_BROWSERS_PATH is unset."""
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Caches" / "ms-playwright"
    if sys.platform == "win32":
        local = os.environ.get("LOCALAPPDATA")
        base = Path(local) if local else Path.home() / "AppData" / "Local"
        return base / "ms-playwright"
    xdg = os.environ.get("XDG_CACHE_HOME")
    return (Path(xdg) if xdg else Path.home() / ".cache") / "ms-playwright"


def _browsers_cache_path() -> Path:
    """Return the root path where Playwright stores browser binaries.

    Follows Playwright's own rule: ``0`` means the folder inside its package.
    """
    override = os.environ.get("PLAYWRIGHT_BROWSERS_PATH")
    if override == _BUNDLED_BROWSERS_VALUE:
        bundled = _bundled_browsers_path()
        if bundled is not None:
            return bundled
    elif override:
        return Path(override).expanduser()
    return _default_browsers_path()


def _read_chromium_revision(browsers_json: Path) -> str | None:
    """Pull the headless shell revision out of a Playwright ``browsers.json``."""
    import json

    try:
        data = json.loads(browsers_json.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    for browser in data.get("browsers", []):
        if browser.get("name") == _HEADLESS_SHELL_BROWSER:
            revision = browser.get("revision")
            return str(revision) if revision is not None else None
    return None


def _expected_chromium_revision() -> str | None:
    """Revision string Playwright was built against (e.g. ``"1217"``).

    ``None`` means "unknown" -- treat as "do install" so a missing
    browsers.json never short-circuits the bootstrap path.
    """
    try:
        import playwright as _pw
    except ImportError:
        return None
    for path in Path(_pw.__file__).parent.rglob("browsers.json"):
        return _read_chromium_revision(path)
    return None


def _shell_in(directory: Path) -> Path | None:
    """The headless shell path under *directory*, if Playwright finished installing it.

    A path that cannot run counts, so a crawl reports it and installs nothing over it.
    """
    if not (directory / _INSTALL_COMPLETE_MARKER).is_file():
        return None
    matches = (path for path in sorted(directory.rglob("*")) if path.name in _HEADLESS_SHELL_NAMES)
    return next(matches, None)


def headless_shell_executable() -> Path | None:
    """The headless shell binary at the revision Playwright expects, or None if absent.

    With the revision unknown, any installed revision counts.
    """
    root = _browsers_cache_path()
    if not root.is_dir():
        return None
    expected = _expected_chromium_revision()
    if expected is None:
        candidates = sorted(root.glob(f"{_HEADLESS_SHELL_DIR_PREFIX}*"))
    else:
        candidates = [root / f"{_HEADLESS_SHELL_DIR_PREFIX}{expected}"]
    for directory in candidates:
        executable = _shell_in(directory)
        if executable is not None:
            return executable
    return None


def chromium_installed() -> bool:
    """Return True if the headless shell a browser-mode crawl launches is on disk."""
    return headless_shell_executable() is not None


def _bootstrap_lock_path() -> Path:
    """Lock file serializing Chromium installs into the browsers cache."""
    root = _browsers_cache_path()
    root.mkdir(parents=True, exist_ok=True)
    return root / ".lilbee-bootstrap.lock"


def crawler_browsers_path() -> Path:
    """Public accessor for the crawler browser cache root.

    Used by the HTTP status endpoint to tell plugins where Chromium
    lives. The underlying resolver stays private because callers should
    not depend on the Playwright-specific directory layout.
    """
    return _browsers_cache_path()


def _bytes_from_stdout(line: str) -> tuple[int, int] | None:
    """Extract (downloaded_bytes, total_bytes) from a Playwright stdout line.

    Matches the ``NN% of N.N MiB`` shape Playwright 1.58+ emits for the
    Chromium download. Returns None when the line doesn't match. The
    percent and total both parse out of the same line so callers never
    have to handle a missing total.
    """
    match = _PROGRESS_LINE_RE.search(line)
    if match is None:
        return None
    pct = int(match.group(1))
    raw_total = float(match.group(2))
    unit = match.group(3).lower()
    scale = _BYTE_UNIT_SCALE.get(unit, 1)
    total = int(raw_total * scale)
    downloaded = int(total * pct / 100)
    return downloaded, total


def _emit_setup_start(on_progress: DetailedProgressCallback | None) -> None:
    if on_progress is None:
        return
    on_progress(
        EventType.SETUP_START,
        SetupStartEvent(
            component=_CHROMIUM_COMPONENT,
            size_estimate_bytes=_CHROMIUM_SIZE_ESTIMATE_BYTES,
        ),
    )


def _emit_setup_done(
    on_progress: DetailedProgressCallback | None,
    *,
    success: bool,
    error: str | None,
    client_error: str | None = None,
) -> None:
    if on_progress is None:
        return
    on_progress(
        EventType.SETUP_DONE,
        SetupDoneEvent(
            component=_CHROMIUM_COMPONENT,
            success=success,
            error=error,
            client_error=client_error,
        ),
    )


async def _drain_stdout_to_progress(
    stream: asyncio.StreamReader,
    on_progress: DetailedProgressCallback | None,
) -> None:
    while True:
        line_bytes = await stream.readline()
        if not line_bytes:
            return
        line = line_bytes.decode(errors="replace").rstrip()
        parsed = _bytes_from_stdout(line)
        if parsed is None or on_progress is None:
            continue
        downloaded, total = parsed
        on_progress(
            EventType.SETUP_PROGRESS,
            SetupProgressEvent(
                component=_CHROMIUM_COMPONENT,
                downloaded_bytes=downloaded,
                total_bytes=total,
                detail=line,
            ),
        )


async def _drain_stderr(stream: asyncio.StreamReader, tail: list[str]) -> None:
    while True:
        line_bytes = await stream.readline()
        if not line_bytes:
            return
        tail.append(line_bytes.decode(errors="replace").rstrip())


_PLAYWRIGHT_MISSING_HINT = (
    "Chromium bootstrap requires the playwright Python package, which is "
    "bundled with the release binary and the lilbee[crawler] extra. "
    "Reinstall with 'pip install lilbee[crawler]' or download a fresh "
    "release binary."
)


def _resolve_playwright_runner() -> tuple[list[str], dict[str, str]]:
    """Return ``(argv_prefix, env)`` for invoking ``playwright install``.

    Spawns Playwright's bundled Node driver directly so the call works under a
    pip install, ``uv tool install``, or a frozen (Nuitka onefile) binary. Falls
    back to ``[sys.executable, '-m', 'playwright']`` for unfrozen builds when the
    driver lookup fails; re-raises for frozen builds, where ``sys.executable``
    is the lilbee exe and ``-m playwright`` would leak into typer.
    """
    try:
        from playwright._impl._driver import compute_driver_executable, get_driver_env
    except ImportError as exc:
        raise for_client(CrawlerBrowserError(_PLAYWRIGHT_MISSING_HINT)) from exc
    try:
        driver_exe, driver_cli = compute_driver_executable()
    except Exception:
        if not is_frozen():
            return [sys.executable, "-m", "playwright"], dict(os.environ)
        raise
    return [str(driver_exe), str(driver_cli)], dict(get_driver_env())


def install_deps_command() -> str:
    """The shell command that installs the system libraries Chromium needs.

    Built from the same runner as ``playwright install``, so it runs on a frozen
    build and on a tool install, where no ``playwright`` is on PATH. Raises
    :class:`CrawlerBrowserError` when no runner is available.
    """
    argv, _env = _resolve_playwright_runner()
    return shlex.join([*argv, "install-deps", "chromium"])


async def bootstrap_chromium(
    on_progress: DetailedProgressCallback | None = None,
) -> None:
    """Run ``playwright install --only-shell chromium`` as a subprocess, emitting events.

    Short-circuits when ``chromium_installed()`` is already True. Emits
    ``setup_start`` before spawning, ``setup_progress`` for each recognizable
    progress line on stdout, and ``setup_done`` on exit (``success=False`` plus
    the subprocess stderr tail on failure). Raises :class:`CrawlerBrowserError`
    with the tail so task workers route to FAILED cleanly.
    """
    if chromium_installed():
        _emit_setup_done(on_progress, success=True, error=None)
        return

    # Two callers (a second POST /setup/crawler, or a crawl bootstrapping on
    # first use) would unpack a browser bundle into the same directory and
    # corrupt it. On disk, not in memory, because the CLI and MCP are separate
    # processes sharing this path. thread_local=False because the acquire runs
    # in a worker thread and the release on the loop thread; with the default
    # the release would not count and the lock would never be freed.
    lock = FileLock(str(_bootstrap_lock_path()), thread_local=False)
    try:
        await asyncio.to_thread(lock.acquire, timeout=_BOOTSTRAP_LOCK_TIMEOUT_S)
    except FileLockTimeout as exc:
        message = (
            "Timed out waiting for another Chromium install to finish. "
            "If no other lilbee process is installing, retry."
        )
        _emit_setup_done(on_progress, success=False, error=message)
        raise for_client(CrawlerBrowserError(message)) from exc
    try:
        # The install we were queued behind may have been the one we needed.
        if chromium_installed():
            _emit_setup_done(on_progress, success=True, error=None)
            return
        await _install_chromium(on_progress)
    finally:
        lock.release()


async def _install_chromium(on_progress: DetailedProgressCallback | None) -> None:
    """Run the install subprocess. Caller holds the bootstrap lock."""
    _emit_setup_start(on_progress)

    try:
        runner, runner_env = _resolve_playwright_runner()
    except CrawlerBrowserError as exc:
        _emit_setup_done(on_progress, success=False, error=str(exc), client_error=client_text(exc))
        raise

    proc = await asyncio.create_subprocess_exec(
        *runner,
        "install",
        "--only-shell",
        "chromium",
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        env=runner_env,
    )
    # mypy narrowing: asyncio.create_subprocess_exec with PIPE guarantees
    # non-None streams at runtime; the asserts only satisfy the type checker.
    assert proc.stdout is not None  # noqa: S101
    assert proc.stderr is not None  # noqa: S101

    stderr_tail: list[str] = []
    try:
        await asyncio.gather(
            _drain_stdout_to_progress(proc.stdout, on_progress),
            _drain_stderr(proc.stderr, stderr_tail),
        )
        returncode = await proc.wait()
    finally:
        # On cancel (SSE client disconnect) or any error, don't leave the
        # ~180MB chromium install running orphaned; terminate, then kill.
        await _terminate_process(proc)

    if returncode != 0:
        tail = "\n".join(stderr_tail[-10:]) or f"exit code {returncode}"
        words = f"Chromium bootstrap failed (exit {returncode}). Check the server logs for details."
        _emit_setup_done(on_progress, success=False, error=tail, client_error=words)
        raise for_client(
            CrawlerBrowserError(f"Chromium bootstrap failed (exit {returncode}): {tail}"), words
        )

    _emit_setup_done(on_progress, success=True, error=None)


_TERMINATE_TIMEOUT_S = 5.0


async def _terminate_process(proc: asyncio.subprocess.Process) -> None:
    """Terminate then kill *proc* if it is still running, and reap it.

    Best-effort and re-cancel-safe: the waits are shielded so a second
    cancellation while unwinding cannot leave the child orphaned.
    """
    if proc.returncode is not None:
        return
    with contextlib.suppress(ProcessLookupError):
        proc.terminate()
    with contextlib.suppress(TimeoutError, asyncio.CancelledError):
        await asyncio.wait_for(asyncio.shield(proc.wait()), timeout=_TERMINATE_TIMEOUT_S)
    if proc.returncode is None:
        with contextlib.suppress(ProcessLookupError):
            proc.kill()
        # SIGKILL is uncatchable so the reap should be near-instant; cap it anyway
        # so a wedged reap can't hang the cleanup path indefinitely.
        with contextlib.suppress(TimeoutError, asyncio.CancelledError):
            await asyncio.wait_for(asyncio.shield(proc.wait()), timeout=_TERMINATE_TIMEOUT_S)
