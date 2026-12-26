"""The record of the model cache files whose bytes lilbee itself wrote."""

from __future__ import annotations

import logging
import os
from pathlib import Path

log = logging.getLogger(__name__)

_REPO_DIR_PREFIX = "models--"
_RECORD_NAME = "transfers"


def note_transfer(models_dir: Path, path: Path) -> None:
    """Record that lilbee wrote the cache entry *path*, and the blob it links to.

    A record that cannot be written is logged, and a removal then keeps the file.
    """
    try:
        repo_dir = _repo_dir(models_dir, path)
        record = _record_path(repo_dir)
        lines = [_record_line(repo_dir, path)]
        if path.is_symlink():
            blob = repo_dir / "blobs" / Path(os.readlink(path)).name
            lines += [_record_line(repo_dir, blob)] if os.path.lexists(blob) else []
        if any(len(line.splitlines()) > 1 for line in lines):
            raise ValueError("a file name with a line break does not fit the record")
        record.parent.mkdir(parents=True, exist_ok=True)
        with record.open("a", encoding="utf-8") as handle:
            handle.writelines(f"{line}\n" for line in lines)
    except (OSError, ValueError):
        log.warning("Could not record the download of %s", path, exc_info=True)


def transferred_files(repo_dir: Path) -> set[Path]:
    """The entries of *repo_dir* that lilbee wrote and that nothing has replaced since."""
    try:
        text = _record_path(repo_dir).read_text(encoding="utf-8", errors="replace")
    except FileNotFoundError:
        return set()
    except OSError:
        log.warning("Could not read the download record of %s", repo_dir, exc_info=True)
        return set()
    lines = set(text.splitlines())
    names = {line.partition(" ")[2] for line in lines}
    entries = (p for p in repo_dir.rglob("*") if p.relative_to(repo_dir).as_posix() in names)
    return {p for p in entries if _record_line(repo_dir, p) in lines}


def drop_spent_record(repo_dir: Path) -> None:
    """Delete the record of *repo_dir* once it describes no entry that is left."""
    if transferred_files(repo_dir):
        return
    try:
        _record_path(repo_dir).unlink(missing_ok=True)
    except OSError:
        log.warning("Could not delete the download record of %s", repo_dir, exc_info=True)


def _repo_dir(models_dir: Path, path: Path) -> Path:
    """The repo folder above *path*; a link in either path does not matter."""
    for folder in path.parents:
        if folder.parent.samefile(models_dir):
            return folder
    raise ValueError(f"{path} is not in {models_dir}")


def _record_path(repo_dir: Path) -> Path:
    name = repo_dir.name.removeprefix(_REPO_DIR_PREFIX)
    return repo_dir.parent / "manifests" / name / _RECORD_NAME


def _record_line(repo_dir: Path, path: Path) -> str:
    """The write time and the name of an entry; a link has a write time of its own."""
    return f"{path.lstat().st_mtime_ns} {path.relative_to(repo_dir).as_posix()}"
