"""Delete the files of one installed model from the HuggingFace cache layout.

A snapshot entry links to a blob of its repo folder, and that blob can link on
into the store that every repo of the cache shares. huggingface_hub owns that
store, so it unlinks the blobs and collects the store entries no link names.
"""

from __future__ import annotations

import errno
import logging
import os
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from filelock import FileLock

from lilbee.catalog.download import extended_path
from lilbee.catalog.formats import WEIGHT_SUFFIXES
from lilbee.catalog.transfers import is_recorded, note_transfer
from lilbee.core.client_text import for_client

log = logging.getLogger(__name__)

_MAX_LINK_HOPS = 40
_BLOBS_DIR = "blobs"
# Folders that hold only bookkeeping: nothing in them keeps a repo folder alive.
_BOOKKEEPING_DIRS = frozenset({"refs", ".no_exist"})
_LOCKS_DIR = ".locks"
# The library logs each file it cannot delete, with a traceback, under this name.
_LIBRARY_DELETE_LOGGER = "huggingface_hub.utils._cache_manager"
# What an operating system answers for a file that a program holds open.
_IN_USE_ERRNOS = frozenset({errno.EBUSY, errno.ETXTBSY})
_IN_USE_WINERRORS = frozenset({32, 33})  # sharing violation, lock violation


class ModelRemoveError(ValueError):
    """Some files of a model could not be deleted; the model stays installed."""


def removal_refusal(
    ref: str, path: object, reason: str, *, in_use: bool = False
) -> ModelRemoveError:
    """The sentence for one file of *ref* that the file system keeps."""
    hint = " Stop the program that uses the model, then remove it again." if in_use else ""
    return for_client(
        ModelRemoveError(f"Could not delete {path} of {ref}: {reason}.{hint}"),
        f"Could not delete a file of {ref}. Check the server logs for details.",
    )


@dataclass(frozen=True)
class DeletionPlan:
    """What one removal unlinks: snapshot entries and blob entries of one repo folder."""

    root: Path
    repo_dir: Path
    entries: tuple[Path, ...]
    blobs: tuple[Path, ...]
    # Full paths of the model files that the plan leaves: no record matches them.
    unrecorded: tuple[str, ...] = ()

    def execute(self, ref: str) -> int:
        """Delete the planned files and return the bytes the file system got back.

        A file that stays raises ``ModelRemoveError``, after the links that were
        dropped are put back, so a second removal finds the same files again.
        """
        payloads = _payloads((*self.entries, *self.blobs))
        links = {p: os.readlink(p) for p in (*self.entries, *self.blobs) if p.is_symlink()}
        # Weights go last: while one is left, a second run can still name the file set.
        stuck: tuple[Path, OSError | None] | None
        stuck = _unlink(sorted(self.entries, key=lambda p: p.suffix in WEIGHT_SUFFIXES))
        if stuck is None:
            _delete_blobs(self.root, self.blobs)
            left = [p for p in self.blobs if os.path.lexists(p)]
            left += _orphaned(self.root, payloads)
            stuck = (left[0], None) if left else None
        if stuck is not None:
            _restore(self.root, self.repo_dir, links)
            raise _refusal(ref, *stuck)
        _prune(self.repo_dir)
        return sum(size for path, size in payloads.items() if not os.path.lexists(path))


def link_chain(entry: Path) -> list[Path]:
    """*entry* and each path it links through; the last one holds the bytes."""
    chain = [entry]
    for _ in range(_MAX_LINK_HOPS):
        if not chain[-1].is_symlink():
            break
        chain.append(Path(os.path.normpath(chain[-1].parent / _plain_target(chain[-1]))))
    return chain


def _plain_target(link: Path) -> str:
    """The target of *link* without the Windows extended-length prefix."""
    target = os.readlink(link)
    if target.startswith("\\\\?\\UNC\\"):
        return "\\\\" + target[8:]
    return target.removeprefix("\\\\?\\")


def _within(path: Path, root: Path) -> bool:
    return Path(os.path.abspath(path)).is_relative_to(os.path.abspath(root))


def _payloads(entries: Iterable[Path]) -> dict[Path, int]:
    """Size of every file that holds bytes of *entries*, keyed by its path."""
    sizes: dict[Path, int] = {}
    for entry in entries:
        path = link_chain(entry)[-1]
        if path.is_file():
            sizes[path] = path.stat().st_size
    return sizes


def _unlink(paths: Iterable[Path]) -> tuple[Path, OSError] | None:
    """Unlink *paths* in order; stop at the first the file system refuses and return it."""
    for path in paths:
        try:
            path.unlink(missing_ok=True)
        except OSError as exc:
            log.debug("Could not delete %s", path, exc_info=True)
            return path, exc
    return None


def _refusal(ref: str, path: Path, exc: OSError | None) -> ModelRemoveError:
    """Why *path* stayed: the error of the unlink, or what the folder shows when there is none."""
    if exc is None:
        # The library logs its own failures: a folder with no write right is the one visible cause.
        writable = os.access(path.parent, os.W_OK)
        reason = "the file is still there" if writable else os.strerror(errno.EACCES)
        return removal_refusal(ref, path, reason, in_use=writable)
    # Only Windows sets winerror.
    winerror = getattr(exc, "winerror", None)  # style-check: allow-smell
    in_use = exc.errno in _IN_USE_ERRNOS or winerror in _IN_USE_WINERRORS
    return removal_refusal(ref, path, exc.strerror or str(exc), in_use=in_use)


def _delete_blobs(root: Path, blobs: tuple[Path, ...]) -> None:
    """Unlink *blobs* and drop the shared-store entries that no repo links to any more."""
    from huggingface_hub import DeleteCacheStrategy

    strategy = DeleteCacheStrategy(
        expected_freed_size=0,
        blobs=frozenset(blobs),
        refs=frozenset(),
        repos=frozenset(),
        snapshots=frozenset(),
        cache_dir=Path(os.path.abspath(root)),
    )
    library = logging.getLogger(_LIBRARY_DELETE_LOGGER)
    library.addFilter(_keep_for_debug)
    try:
        strategy.execute()
    except OSError:
        # The caller reports each blob that is still there.
        log.debug("Could not delete the cache blobs", exc_info=True)
    finally:
        library.removeFilter(_keep_for_debug)


def _keep_for_debug(record: logging.LogRecord) -> bool:
    """Move a library log record to the debug level: the caller says what stayed."""
    log.debug(record.getMessage(), exc_info=record.exc_info)
    return False


def _orphaned(root: Path, payloads: dict[Path, int]) -> list[Path]:
    """Store files among *payloads* that the collection could not delete.

    A store file without its list of references is never collected, by design
    of huggingface_hub, so it does not count.
    """
    store = root / _BLOBS_DIR
    left = [
        p
        for p in payloads
        if _within(p, store) and p.is_file() and p.with_name(f"{p.name}.refs").is_file()
    ]
    if not left:
        return []
    linked = {link_chain(link)[-1] for link in root.glob("*/blobs/*") if link.is_symlink()}
    return [p for p in left if p not in linked]


def _restore(root: Path, repo_dir: Path, links: dict[Path, str]) -> None:
    """Put back each dropped link; one that the record names gets its new write time there."""
    for path, target in links.items():
        if not os.path.lexists(path):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.symlink_to(target)
            if is_recorded(repo_dir, [path]):
                note_transfer(root, path)


def _prune(repo_dir: Path) -> None:
    """Remove the empty folders of *repo_dir*, and all of it once it holds no model file.

    Every folder stays while a download holds one of the repo's file locks.
    A download takes its first lock after it makes its folders; nothing guards
    that gap.
    """
    if not repo_dir.is_dir() or repo_dir.is_symlink() or _downloading(repo_dir):
        return
    # A linked folder is content: the walk does not enter it.
    walk = [
        (Path(d), files + [name for name in dirs if os.path.islink(os.path.join(d, name))])
        for d, dirs, files in os.walk(repo_dir, topdown=False)
    ]
    bookkeeping = tuple(repo_dir / name for name in _BOOKKEEPING_DIRS)
    in_use = any(files and not any(d.is_relative_to(b) for b in bookkeeping) for d, files in walk)
    for folder, files in walk:
        if not in_use:
            _unlink(folder / name for name in files)
        try:
            folder.rmdir()
        except OSError:
            continue


def _downloading(repo_dir: Path) -> bool:
    """True while a download holds one of its file locks for *repo_dir*."""
    for lock in (repo_dir.parent / _LOCKS_DIR / repo_dir.name).glob("*.lock"):
        try:
            with FileLock(extended_path(lock), timeout=0):
                pass
        except (OSError, NotImplementedError):  # held (Timeout), or the file system cannot say
            return True
    return False
