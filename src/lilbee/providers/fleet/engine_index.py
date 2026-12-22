"""The published list of engine packs: fetch it, cache it and pick the newest offer."""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from importlib import resources
from pathlib import Path
from typing import Any, cast

import httpx
from packaging.specifiers import InvalidSpecifier, SpecifierSet
from packaging.version import InvalidVersion, Version

from lilbee.providers.fleet.engine_record import (
    RECORD_FILE,
    Manifests,
    PackRecordError,
    build_manifests,
    wheel_cell,
)

log = logging.getLogger(__name__)

CACHE_NAME = ".engine-index.json"
CACHE_TTL_S = 24 * 3600
FETCH_TIMEOUT_S = 10.0
REFRESH_THREAD = "engine-index-refresh"
_RANGE_FIELD = "lilbee"
_BUILD_NUMBER_FLOOR = 0

Row = dict[str, Any]


def compiled_rows() -> list[Row]:
    """The rows of the record that ships with lilbee."""
    record = resources.files("lilbee.providers.fleet").joinpath(RECORD_FILE)
    text = record.read_text(encoding="utf-8")
    rows: list[Row] = json.loads(text)
    return rows


def _check_ranges(rows: list[Row]) -> None:
    """Refuse a row whose ``lilbee`` range is not a version specifier."""
    for row in rows:
        if _RANGE_FIELD not in row:
            continue
        spec = row[_RANGE_FIELD]
        # The list is untyped JSON, and SpecifierSet also accepts a list.
        if not isinstance(spec, str):
            raise PackRecordError(f"{row.get('file')}: the range {spec!r} is not text.")
        try:
            SpecifierSet(spec)
        except InvalidSpecifier as error:
            raise PackRecordError(
                f"{row.get('file')}: the range {spec!r} is not a version specifier."
            ) from error


def checked_rows(data: object) -> list[Row] | None:
    """*data* as a published list, or ``None`` when any row is not usable."""
    try:
        build_manifests(data)
        rows = cast(list[Row], data)
        _check_ranges(rows)
    except PackRecordError as error:
        log.debug("The published engine list is not usable: %s", error)
        return None
    return rows


def fetch_index(url: str) -> list[Row] | None:
    """The checked rows of the list at *url*, or ``None`` for a list that cannot be used."""
    try:
        response = httpx.get(url, timeout=FETCH_TIMEOUT_S, follow_redirects=True)
        response.raise_for_status()
        data = response.json()
    except (httpx.HTTPError, httpx.InvalidURL, OSError, ValueError) as error:
        log.debug("The published engine list at %s cannot be read: %s", url, error)
        return None
    return checked_rows(data)


def public_version(version: str) -> Version:
    """The public part of a wheel version: the text before a ``+`` local label."""
    return Version(version.split("+")[0])


def _order(version: str, build: int) -> tuple[Version, int]:
    """The order of two builds: the public version, then the build number."""
    return public_version(version), build


def _in_range(row: Row, lilbee_version: str) -> bool:
    spec = row.get(_RANGE_FIELD)
    return not spec or lilbee_version in SpecifierSet(spec)


def offer(
    rows: list[Row],
    engine: str,
    cell: str,
    installed: tuple[str, int] | None,
    lilbee_version: str,
) -> Row | None:
    """The newest row for *engine* in *cell* that beats the *installed* build, else ``None``."""
    if installed is None:
        return None
    try:
        current = _order(*installed)
    except InvalidVersion:
        return None
    best: tuple[tuple[Version, int], Row] | None = None
    for row in rows:
        try:
            parts = wheel_cell(row["file"], row["file"])
            key = _order(parts.version, parts.build)
        except (PackRecordError, InvalidVersion):
            continue
        if (parts.engine, parts.key) != (engine, cell) or not _in_range(row, lilbee_version):
            continue
        if best is None or key > best[0]:
            best = (key, row)
    if best is None or best[0] <= current:
        return None
    return best[1]


def _slot(row: Row) -> tuple[str, str, str]:
    """The engine, version and cell of a row: the key that the digest table holds once."""
    parts = wheel_cell(row["file"], row["file"])
    return parts.engine, parts.version, parts.key


def build_number(rows: list[Row], sha256: str) -> int:
    """The build number of the row with this digest; zero for a digest no row names."""
    for row in rows:
        if row["sha256"] == sha256:
            return wheel_cell(row["file"], row["file"]).build
    return _BUILD_NUMBER_FLOOR


class PublishedIndex:
    """The published rows of this process: read from the cache folder, refreshed once."""

    def __init__(self) -> None:
        self._rows: list[Row] | None = None
        self._cache: Path | None = None
        self._checked: dict[tuple[str, Path], bool] = {}
        self._started: set[tuple[str, Path]] = set()
        # Never held during a request, so a reader does not wait on the network.
        self._state = threading.RLock()
        self._fetching = threading.Lock()
        self._table: Manifests | None = None
        self._table_rows: list[Row] | None = None

    def rows(self, engines_folder: Path) -> list[Row]:
        """The published rows held in the cache of *engines_folder*; empty without a cache."""
        with self._state:
            if self._rows is None or self._cache != engines_folder:
                self._cache = engines_folder
                self._rows = _read_cache(engines_folder / CACHE_NAME) or []
            return self._rows

    def effective_rows(self, engines_folder: Path) -> list[Row]:
        """The compiled rows plus the cached published rows for a wheel the record lacks."""
        return compiled_rows() + self._extra(engines_folder)

    def _extra(self, engines_folder: Path) -> list[Row]:
        known = {_slot(row) for row in compiled_rows()}
        return [r for r in self.rows(engines_folder) if _slot(r) not in known]

    def manifests(self, engines_folder: Path) -> Manifests:
        """The digest table of the published rows the compiled record lacks."""
        with self._state:
            rows = self.rows(engines_folder)
            if self._table is None or self._table_rows is not rows:
                extra = self._extra(engines_folder)
                self._table = build_manifests(extra) if extra else {}
                self._table_rows = rows
            return self._table

    def refresh_in_background(self, url: str, engines_folder: Path) -> None:
        """Start ``refresh`` on a thread, once for each list and folder, and return at once."""
        place = (url, engines_folder)
        with self._state:
            if not url or place in self._started:
                return
            self._started.add(place)
        threading.Thread(target=self.refresh, args=place, name=REFRESH_THREAD, daemon=True).start()

    def refresh(self, url: str, engines_folder: Path, *, now: float | None = None) -> bool:
        """Read the list at *url* unless the cache is fresh; once for each list and folder.

        Blocks for the request, and for a request that another thread has under way.
        False when that one read failed, on every call; the cached rows then stay in use.
        """
        if not url:
            return True
        place = (url, engines_folder)
        with self._fetching:
            current = self._checked.get(place)
            if current is None:
                current = self._read(url, engines_folder, time.time() if now is None else now)
                self._checked[place] = current
            return current

    def _read(self, url: str, engines_folder: Path, moment: float) -> bool:
        """Take the list from a fresh cache or from *url*; False when neither gives one."""
        cache = engines_folder / CACHE_NAME
        if _fresh(cache, moment) and _read_cache(cache) is not None:
            return True
        fetched = fetch_index(url)
        if fetched is None:
            return False
        with self._state:
            self._rows, self._cache = fetched, engines_folder
        _write_cache(cache, fetched)
        return True

    def reset(self) -> None:
        """Forget the rows and the once-only check."""
        with self._state:
            self._rows = self._cache = self._table = self._table_rows = None
            self._checked.clear()
            self._started.clear()


def _read_cache(cache: Path) -> list[Row] | None:
    try:
        data = json.loads(cache.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return checked_rows(data)


def _fresh(cache: Path, moment: float) -> bool:
    try:
        return moment - cache.stat().st_mtime < CACHE_TTL_S
    except OSError:
        return False


def _write_cache(cache: Path, rows: list[Row]) -> None:
    """Write the cache; a folder that cannot be written leaves the list unused next time."""
    scratch = cache.with_name(f"{cache.name}.{os.getpid()}.tmp")
    try:
        cache.parent.mkdir(parents=True, exist_ok=True)
        scratch.write_text(json.dumps(rows), encoding="utf-8")
        scratch.replace(cache)
    except OSError as error:
        log.debug("The engine list cache %s cannot be written: %s", cache, error)


PUBLISHED = PublishedIndex()
