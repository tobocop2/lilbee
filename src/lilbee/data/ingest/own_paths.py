"""The files that belong to lilbee itself, which no source can be."""

from __future__ import annotations

import os
from collections.abc import Iterable
from pathlib import Path

from lilbee.core.config import CONFIG_FILE_NAME, active_config
from lilbee.core.config.defaults import LOG_DIR_NAME, SOURCES_TABLE, STORE_DIR_NAME
from lilbee.core.project_state import STATE_FILE_NAME
from lilbee.core.system import LOCAL_ROOT_DIRNAME, DiskSpelling, default_data_dir
from lilbee.runtime.engine_lock import host_engine_dir, private_engine_dir
from lilbee.runtime.lock import SYNC_TURN_OWNER_NAME, server_lock_path
from lilbee.runtime.shard_process import SHARDS_DIRNAME

_DATA_DIRNAME = "data"
_NAMES_IN_ROOT = (
    CONFIG_FILE_NAME,
    STATE_FILE_NAME,
    SYNC_TURN_OWNER_NAME,
    SHARDS_DIRNAME,
    LOG_DIR_NAME,
)
_NAMES_IN_LIBRARY = frozenset({*_NAMES_IN_ROOT, _DATA_DIRNAME})


def _paths_of_library(corpus_root: Path) -> list[Path]:
    """The index, engine, settings, state and log paths of the library at *corpus_root*.

    A fan-out worker has a data root and an engine folder of its own, so the paths
    come from the library's root and the host, the same in every process.
    """
    engines = (host_engine_dir(), private_engine_dir(corpus_root))
    return [active_config().data_dir, *engines, *(corpus_root / name for name in _NAMES_IN_ROOT)]


def _has_library_files(folder: Path) -> bool:
    """Whether *folder* holds the index or the server lock of a library."""
    data = folder / _DATA_DIRNAME
    marks = (data / STORE_DIR_NAME / f"{SOURCES_TABLE}.lance", server_lock_path(data))
    return any(os.path.exists(mark) for mark in marks)


class OwnPaths:
    """The paths of the open library, of the host and of each other library on the disk.

    One instance serves one walk or one add, and shares the *spelling* of it. The
    documents folder is the library's content: a path in it is not lilbee's own
    because of a folder above it.
    """

    def __init__(self, corpus_root: Path, spelling: DiskSpelling) -> None:
        self._spelling = spelling
        self.paths = frozenset(spelling.of(path) for path in _paths_of_library(corpus_root))
        self._documents = spelling.of(active_config().documents_dir)
        self._default_root = spelling.of(default_data_dir())
        self._libraries: dict[Path, bool] = {}
        self._folders: dict[Path, bool] = {}

    def holds(self, path: Path) -> bool:
        """Whether *path*, with its links resolved, is one of these paths or lies in one."""
        place = self._spelling.of(path)
        for folder in (place, *place.parents):
            if self._is_own(folder):
                return True
            if folder == self._documents:
                return False
        return False

    def holds_listed(self, path: Path) -> bool:
        """:meth:`holds` for a file named as its folder lists it; each folder is asked once."""
        if path.is_symlink():
            return self.holds(path)
        folder = path.parent
        if folder not in self._folders:
            self._folders[folder] = self.holds(folder)
        return self._folders[folder] or self._is_own(self._spelling.of(folder) / path.name)

    def names_in(self, folder: Path, names: Iterable[str]) -> frozenset[str]:
        """Each of *names*, the entries of *folder*, that is lilbee's own in another library."""
        found = _NAMES_IN_LIBRARY.intersection(names)
        if found and self._is_library(self._spelling.of(folder)):
            return found
        return frozenset()

    def _is_own(self, place: Path) -> bool:
        if place in self.paths:
            return True
        return place.name in _NAMES_IN_LIBRARY and self._is_library(place.parent)

    def _is_library(self, folder: Path) -> bool:
        """Whether *folder* is the root of a library: by its place, or by what lilbee left in it."""
        if folder not in self._libraries:
            self._libraries[folder] = (
                folder.name == LOCAL_ROOT_DIRNAME
                or folder == self._default_root
                or _has_library_files(folder)
            )
        return self._libraries[folder]
