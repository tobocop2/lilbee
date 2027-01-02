"""Manifest store keyed by ``(hf_repo, gguf_filename)`` over the HF cache.

Canonical ref: ``<hf_repo>/<gguf_filename>``. Two quants of the same
repo are two distinct installations. Manifests live at
``manifests/<repo--repo>/<filename>.json``; blobs at
``models--<repo--repo>/blobs/<sha>``. A model of another format is keyed by
``(hf_repo, format)``: ref ``<org>/<repo>#<format>``, manifest ``<format>.json``.
"""

from __future__ import annotations

import contextlib
import fnmatch
import hashlib
import json
import logging
import os
import re
import shutil
import sys
import tempfile
from collections.abc import Iterable, Iterator
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING

from lilbee.catalog.content import is_drafter_file
from lilbee.catalog.download import cached_file_path, removal_guard, repo_is_downloading
from lilbee.catalog.formats import select_files, with_whole_sets
from lilbee.catalog.header_probe import local_header
from lilbee.catalog.query import reclassify_by_name
from lilbee.catalog.refs import (
    DEFAULT_MMPROJ_PATTERN,
    FORMAT_SEPARATOR,
    ModelRef,
    canonical_ref,
    first_file_ref,
    format_native_gguf_ref,
    invalid_repo_id_message,
    is_bare_hf_repo,
    is_gguf_filename,
    matching_ref,
    model_format,
    names_gguf,
    parse_model_ref,
    repo_key,
    split_shard_filenames,
)
from lilbee.catalog.transfers import (
    drop_spent_record,
    is_recorded,
    note_transfer,
    transferred_files,
)
from lilbee.catalog.types import ModelFormat, ModelTask
from lilbee.catalog.xdna import read_checkpoint, read_task, ticket_path, ticket_paths
from lilbee.core.client_text import for_client
from lilbee.core.config.model import cfg
from lilbee.core.file_replace import replace_past_sharing_refusal
from lilbee.core.security import validate_path_within
from lilbee.core.system import is_own_models_dir
from lilbee.modelhub.cache_delete import DeletionPlan, link_chain, removal_refusal
from lilbee.providers import gguf_meta
from lilbee.providers.base import ProviderError
from lilbee.providers.fleet.engines.choice import loadable_refs
from lilbee.providers.roles import WorkerRole

if TYPE_CHECKING:
    from typing import BinaryIO

    from lilbee.catalog.models import CatalogModel

log = logging.getLogger(__name__)

_HASH_CHUNK_SIZE = 8192  # bytes read per iteration when hashing
# llama.cpp pooling types a GGUF header states: none marks a decoder, rank a reranker.
_NO_POOLING = 0
_RANK_POOLING = 4
_REPO_SEGMENT_RE = re.compile(r"^[a-zA-Z0-9._-]+/[a-zA-Z0-9._-]+$")
# A GGUF filename, optionally under repo subdirectories (unsloth stores quants
# in e.g. ``Q4_K_M/Model-...-00001-of-00003.gguf``). Path separators are allowed;
# ``..`` and absolute paths are rejected in the validator to stay inside the repo.
_FILENAME_RE = re.compile(r"^[a-zA-Z0-9._/-]+\.gguf$")
_ENTRY_FILENAME_RE = re.compile(r"^[a-zA-Z0-9._/-]+$")

REPO_DIR_SEPARATOR = "--"
_MANIFEST_SUFFIX = ".json"


def _validate_hf_repo(hf_repo: str) -> str:
    """Validate that a HuggingFace repo id has the form ``org/name``."""
    if not hf_repo or not _REPO_SEGMENT_RE.match(hf_repo) or ".." in hf_repo:
        raise for_client(ValueError(invalid_repo_id_message(hf_repo)))
    return hf_repo


def _validate_gguf_filename(filename: str, fmt: ModelFormat = ModelFormat.GGUF) -> str:
    """Validate an entry filename, allowing repo subdirectories but no traversal.

    A GGUF filename ends in ``.gguf``; the entry file of another format takes any suffix.
    """
    pattern = _FILENAME_RE if fmt == ModelFormat.GGUF else _ENTRY_FILENAME_RE
    if not filename or not pattern.match(filename) or ".." in filename or filename.startswith("/"):
        raise for_client(ValueError(f"Invalid gguf_filename: '{filename}'"))
    return filename


_REF_SHAPE_HINT = "Use '<org>/<repo>/<filename>.gguf'."


def parse_hf_ref(ref: str) -> tuple[str, str]:
    """Split ``<org>/<repo>/<file>.gguf`` into ``(hf_repo, gguf_filename)``.

    The repo is always the first two segments (``<org>/<repo>``); everything
    after is the filename, which may include repo subdirectories (unsloth stores
    quants under e.g. ``Q4_K_M/Model-...-00001-of-00003.gguf``).
    """
    parsed = parse_model_ref(ref)
    if not parsed.filename:
        raise for_client(
            ValueError(f"Model ref '{ref}' is not a HuggingFace ref. {_REF_SHAPE_HINT}")
        )
    return _validate_hf_repo(parsed.hf_repo), _validate_gguf_filename(parsed.filename)


def _ref_key(ref: str) -> tuple[str, str, ModelFormat]:
    """The ``(hf_repo, gguf_filename, format)`` that keys the manifest of *ref*.

    A non-GGUF ref names no entry file: the repo and the format identify it.
    """
    non_gguf = _non_gguf_repo(ref)
    if non_gguf is not None:
        return non_gguf[0], "", non_gguf[1]
    hf_repo, gguf_filename = parse_hf_ref(ref)
    return hf_repo, gguf_filename, ModelFormat.GGUF


def _non_gguf_repo(ref: str) -> tuple[str, ModelFormat] | None:
    """``(hf_repo, format)`` when *ref* is ``<org>/<repo>#<format>`` of a non-GGUF format.

    ``None`` for every other string, so those keep their GGUF handling. Raises
    ``ValueError`` for a malformed qualifier or an invalid repo id.
    """
    parsed = parse_model_ref(ref)
    if parsed.format == ModelFormat.GGUF:
        return None
    return _validate_hf_repo(parsed.hf_repo), parsed.format


def repo_to_dir(hf_repo: str) -> str:
    """Encode an HF repo for use as a directory name (HF cache convention)."""
    return hf_repo.replace("/", REPO_DIR_SEPARATOR)


@dataclass
class ModelManifest:
    """One installed model's metadata. Identity: ``(hf_repo, gguf_filename)``."""

    hf_repo: str
    gguf_filename: str
    size_bytes: int  # primary (first-shard) blob size; validated against the blob on disk
    task: ModelTask | None  # None: the GGUF header is a helper file's
    downloaded_at: str  # ISO 8601
    blob: str | None = None  # SHA-256 hex of the blob in the HF cache; None pre-install
    # A split GGUF has further shard blobs beyond ``blob``. ``total_size_bytes``
    # is the sum across every shard (None = single file, use ``size_bytes``);
    # ``shard_blobs`` are the non-primary shard digests, so removal frees them all.
    total_size_bytes: int | None = None
    shard_blobs: list[str] = field(default_factory=list)
    format: ModelFormat = ModelFormat.GGUF

    def __post_init__(self) -> None:
        self.format = ModelFormat(self.format)
        # A pull records the chat label for any model it cannot tell apart; the
        # name is the one signal, so every reader gets the same label from here.
        # An unknown task string stays as stored, so the model is still listed.
        labelled = reclassify_by_name(self.ref, self.task or ModelTask.CHAT)
        if labelled != self.task:
            self.task = ModelTask(labelled)

    @property
    def ref(self) -> str:
        return ModelRef(self.hf_repo, self.gguf_filename, self.format).canonical

    @property
    def disk_size_bytes(self) -> int:
        """Total bytes this model occupies on disk, across all shards."""
        return self.total_size_bytes if self.total_size_bytes is not None else self.size_bytes


@dataclass(frozen=True)
class RemovedModel:
    """What removing one model gave back, and the full path of each file it left."""

    freed_bytes: int
    kept_files: tuple[str, ...] = ()


class _HashingWriter:
    """A write-only file wrapper that feeds every chunk written to a SHA-256."""

    def __init__(self, handle: BinaryIO) -> None:
        self._handle = handle
        self.digest = hashlib.sha256()

    def write(self, chunk: bytes) -> int:
        self.digest.update(chunk)
        return self._handle.write(chunk)


def _copy_atomic(source_path: Path, blobs_dir: Path) -> str:
    """Copy *source_path* into *blobs_dir* under the SHA-256 of the bytes copied.

    The bytes are hashed as they are written, so the blob name always matches
    the blob content, even when the source changes during the copy. The copy goes
    to a temp file first and is renamed, so a crash mid-copy leaves only the temp
    file, never a partial blob at the final digest path that callers would treat
    as complete. A blob that already has the digest stays as it is and the temp file
    is dropped, so a running engine that holds the blob open is not disturbed.
    Returns the digest.
    """
    fd, tmp_name = tempfile.mkstemp(dir=str(blobs_dir), suffix=".part")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as dst, source_path.open("rb") as src:
            hashing = _HashingWriter(dst)
            shutil.copyfileobj(src, hashing)
        digest = hashing.digest.hexdigest()
        if (blobs_dir / digest).exists():
            tmp_path.unlink()
        else:
            replace_past_sharing_refusal(tmp_path, blobs_dir / digest)
            note_transfer(blobs_dir.parent.parent, blobs_dir / digest)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    return digest


def _blob_size_matches(blob_file: Path, expected_size: int) -> bool:
    """True iff *blob_file* exists and its byte size equals *expected_size*.

    A blob shorter than the manifest's recorded size is a truncated /
    interrupted download and must not count as installed.
    """
    try:
        return blob_file.stat().st_size == expected_size
    except OSError:
        return False


def _sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(_HASH_CHUNK_SIZE)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


_SHA256_HEX = re.compile(r"[0-9a-f]{64}")
_MAX_LINK_HOPS = 40
# On Windows os.readlink returns an absolute target in the extended form
# (\\?\C:\... or \\?\UNC\server\share\...), which is not equal to the plain path.
_STRIP_EXTENDED_PREFIX = sys.platform == "win32"
_EXTENDED_PREFIX = "\\\\?\\"
_EXTENDED_UNC_PREFIX = "\\\\?\\UNC\\"


def _link_target(link: Path) -> str:
    """The target of *link* as a plain path, as ``os.path.realpath`` gives it on Windows."""
    target = os.readlink(link)
    if not _STRIP_EXTENDED_PREFIX:
        return target
    if target.startswith(_EXTENDED_UNC_PREFIX):
        return "\\\\" + target[len(_EXTENDED_UNC_PREFIX) :]
    return target.removeprefix(_EXTENDED_PREFIX)


def repo_blob_entry(path: Path) -> Path:
    """The ``blobs/<sha256>`` entry of its own repo folder that *path* links to.

    huggingface_hub links a snapshot file to that entry. From 2.x the entry can
    itself link on into the shared store at the cache root
    (``<cache>/blobs/<2 hex>/<xet hash>``), which is outside every repo folder,
    so the link chain stops at the first file directly in a ``blobs/`` folder.
    The first link is always followed: *path* is a snapshot file, and a repo
    subfolder can itself be named ``blobs``. A path that is no link is returned as is.
    """
    for hop in range(_MAX_LINK_HOPS):
        if not path.is_symlink() or (hop and path.parent.name == "blobs"):
            return path
        path = Path(os.path.normpath(path.parent / _link_target(path)))
    return path


def _named_digest(source_path: Path) -> str | None:
    """The digest an HF-cache blob link already carries, or None for a plain file.

    huggingface_hub names a repo's cache blobs by their sha256, so a snapshot
    path that links into a ``blobs/`` dir already carries its digest. Re-hashing
    a multi-GB GGUF only to recompute that name is slow and, on network volumes,
    I/O-fragile enough to fail registration outright.
    """
    name = _cache_blob_name(repo_blob_entry(source_path))
    if name is not None and _SHA256_HEX.fullmatch(name):
        return name
    return None


def _blob_digest(source_path: Path) -> str:
    """Digest for *source_path*, reusing the HF-cache blob name when possible."""
    return _named_digest(source_path) or _sha256_file(source_path)


def _cache_blob_name(entry: Path) -> str | None:
    """Name of the repo blob *entry* in its ``blobs/`` dir, or None outside one."""
    return entry.name if entry.parent.name == "blobs" else None


def _reraise_walk_error(error: OSError) -> None:
    """Re-raise a directory-read fault; a directory that vanished is not one."""
    if not isinstance(error, FileNotFoundError):
        raise error


def _manifest_files(repo_dir: Path) -> list[Path]:
    """Sorted manifest paths under *repo_dir*, quant subdirectories included.

    Raises ``OSError`` when a directory under *repo_dir* cannot be read, so an
    unreadable tree never reads as an empty one.
    """
    found: list[Path] = []
    for dirpath, _dirnames, filenames in os.walk(repo_dir, onerror=_reraise_walk_error):
        found.extend(Path(dirpath) / name for name in filenames if name.endswith(_MANIFEST_SUFFIX))
    return sorted(found)


class ModelRegistry:
    """Read/write manifests and resolve refs to blobs in the HF cache."""

    def __init__(self, models_dir: Path) -> None:
        self._root = models_dir
        self._manifests_dir = models_dir / "manifests"

    def _repo_cache_dir(self, hf_repo: str) -> Path:
        """The HuggingFace cache directory for *hf_repo* under this registry root."""
        return self._root / f"models--{repo_to_dir(hf_repo)}"

    def _repo_manifests(self, hf_repo: str) -> list[ModelManifest]:
        """The manifests of *hf_repo* in any letter case, those of the exact spelling first."""
        name = repo_to_dir(hf_repo)
        try:
            folders = [
                d for d in self._manifests_dir.iterdir() if repo_key(d.name) == repo_key(name)
            ]
        except FileNotFoundError:
            return []
        folders.sort(key=lambda d: (d.name != name, d.name))
        found = (self._load_manifest_file(f) for d in folders for f in _manifest_files(d))
        return [m for m in found if m is not None and repo_key(m.hf_repo) == repo_key(hf_repo)]

    def repo_spelling(self, hf_repo: str) -> str | None:
        """The spelling of *hf_repo* that a manifest of any format holds, the exact one first."""
        return next((m.hf_repo for m in self._repo_manifests(hf_repo)), None)

    def installed_ref(self, ref: str) -> str:
        """The ref of the installed model that *ref* names in any letter case, else *ref*.

        A bare GGUF repo gives the installed spelling of the repo. An NPU tag is no repo id
        and stays as written.
        """
        try:
            parsed = parse_model_ref(ref)
            if parsed.format is ModelFormat.XDNA:
                return ref
            _validate_hf_repo(parsed.hf_repo)
            if parsed.format is ModelFormat.GGUF and not parsed.filename:
                return self._installed_gguf_repo(parsed.hf_repo) or ref
            exact = self._read_manifest(*_ref_key(ref))
        except ValueError:
            return ref
        if exact is not None:
            return exact.ref
        return matching_ref(ref, [m.ref for m in self._repo_manifests(parsed.hf_repo)]) or ref

    def _installed_gguf_repo(self, hf_repo: str) -> str | None:
        """The spelling of *hf_repo* that an installed GGUF has, the exact one first."""
        ggufs = (m for m in self._repo_manifests(hf_repo) if m.format is ModelFormat.GGUF)
        return next((m.hf_repo for m in ggufs if self._blob_present(m)), None)

    def resolve(self, ref: str) -> Path:
        """Return the loadable path for *ref*; ``KeyError`` if not installed.

        ``<org>/<repo>#<format>`` of a non-GGUF format resolves to the snapshot
        directory of that model. The rest of this text covers GGUF refs.

        A single-file GGUF resolves to its content-hashed blob (the snapshot
        file on a cache without symlinks); a split GGUF to its first shard's
        snapshot symlink (so llama.cpp finds the sibling shards).

        The canonical *ref* is ``<org>/<repo>/<file>.gguf`` resolved via the
        lilbee manifest. Two other shapes are accepted as a backwards-compat
        concession for builds already published (whose on-disk layout differs),
        not as the intended contract: a bare ``<org>/<repo>`` (older builds
        persisted these into ``config.toml``) resolves to the one quant of that
        repo that's installed, and a manifest that's missing / unparseable /
        blob-less falls back to whatever GGUF ``huggingface_hub`` reports the
        cache holds for that ref. The HF cache layout is stable, so this lets an
        upgrade keep working without anyone purging their lilbee data dir; it is
        deliberately the exception here, not a pattern to follow elsewhere.
        """
        ref = self.installed_ref(ref)
        parsed = parse_model_ref(ref)
        if parsed.format is ModelFormat.XDNA:
            return self._resolve_ticket(ref, parsed.hf_repo)
        non_gguf = _non_gguf_repo(ref)
        if non_gguf is not None:
            return self._resolve_file_set(ref, *non_gguf)
        return self._resolve_gguf(parsed.canonical)

    def _remove_ticket(self, tag: str) -> bool:
        """Delete the ticket of the NPU model *tag*; the engine keeps its own download."""
        ticket = ticket_path(self._root, tag)
        if not ticket.is_file():
            return False
        ticket.unlink()
        return True

    def _resolve_ticket(self, ref: str, tag: str) -> Path:
        """The ticket of the installed NPU model *tag*; ``KeyError`` if not installed."""
        ticket = ticket_path(self._root, tag)
        if self._ticket_manifest(ticket) is None:
            raise for_client(KeyError(f"Model {ref} not installed"))
        return ticket

    def has_unreadable_ticket(self, ref: str) -> bool:
        """True when *ref* is an NPU model whose ticket exists but cannot be read."""
        try:
            parsed = parse_model_ref(ref)
        except ValueError:
            return False
        if parsed.format is not ModelFormat.XDNA:
            return False
        ticket = ticket_path(self._root, parsed.hf_repo)
        return ticket.is_file() and self._ticket_manifest(ticket) is None

    def _ticket_manifest(self, ticket: Path) -> ModelManifest | None:
        """The manifest an NPU ticket stands for, or None when it is absent or unreadable."""
        try:
            tag = read_checkpoint(ticket)
            task = read_task(ticket)
        except ValueError:
            return None
        return ModelManifest(
            hf_repo=tag,
            gguf_filename="",
            size_bytes=0,
            task=task,
            downloaded_at=datetime.fromtimestamp(ticket.stat().st_mtime, UTC).isoformat(),
            total_size_bytes=0,
            format=ModelFormat.XDNA,
        )

    def _resolve_gguf(self, ref: str) -> Path:
        """Resolve a GGUF ref, or a bare ``<org>/<repo>``, to a loadable path."""
        if is_bare_hf_repo(ref):
            return self._resolve_repo_only(_validate_hf_repo(ref))
        hf_repo, gguf_filename = parse_hf_ref(ref)
        shards = split_shard_filenames(gguf_filename)
        if len(shards) > 1:
            return self._resolve_split(ref, hf_repo, shards)
        manifest = self._read_manifest(hf_repo, gguf_filename)
        if manifest is not None:
            backing = self._manifest_backing_file(manifest)
            if backing is not None:
                return backing
        recovered = self._find_cached_gguf(hf_repo, gguf_filename)
        if recovered is not None:
            self._reregister_from_cache(hf_repo, gguf_filename, recovered)
            return recovered
        if manifest is None:
            raise for_client(KeyError(f"Model {ref} not installed"))
        # Manifest present but neither it nor the cache yields a blob; keep the
        # specific diagnostic so a corrupted cache stays debuggable.
        cache_path = self._repo_cache_dir(manifest.hf_repo)
        if not cache_path.exists():
            raise for_client(KeyError(f"Cache folder missing for {ref}: {cache_path.name}"))
        if manifest.blob is None:
            raise for_client(KeyError(f"Manifest for {ref} has no blob hash; install incomplete"))
        blob_file = cache_path / "blobs" / manifest.blob
        if blob_file.exists():
            raise for_client(
                KeyError(
                    f"Blob for {ref} is truncated: {blob_file.stat().st_size} of "
                    f"{manifest.size_bytes} bytes; re-download required"
                )
            )
        raise for_client(KeyError(f"Blob file missing for {ref}: {manifest.blob}"))

    def _resolve_file_set(self, ref: str, hf_repo: str, fmt: ModelFormat) -> Path:
        """The snapshot directory of the installed *fmt* model of *hf_repo*.

        A non-GGUF engine loads a directory holding the weights, config and
        tokenizer files together, not one blob. ``KeyError`` if not installed.
        """
        manifest = self._read_manifest(hf_repo, "", fmt)
        if manifest is None or self._manifest_backing_file(manifest) is None:
            raise for_client(KeyError(f"Model {ref} not installed"))
        entry = self._snapshot_gguf_path(hf_repo, manifest.gguf_filename)
        if entry is None:
            raise for_client(KeyError(f"Snapshot files missing for {ref}"))
        return _snapshot_root(entry)

    def _resolve_split(self, ref: str, hf_repo: str, shards: list[str]) -> Path:
        """Resolve a split GGUF to its first shard's snapshot symlink.

        llama.cpp loads the whole set from the first shard, locating the siblings
        by filename next to it. Only the snapshot dir co-locates the shards under
        their real names (the blobs dir names them by hash), so hand back the
        symlink, not the blob. Every shard must be present first: the first shard
        alone used to read as installed, registering an unloadable model that a
        re-pull then skipped.
        """
        if not self._split_shards_present(hf_repo, shards[0]):
            raise for_client(
                KeyError(f"Split GGUF {ref} is missing shards; re-pull to fetch the full set")
            )
        first_shard = self._snapshot_gguf_path(hf_repo, shards[0])
        if first_shard is None:
            raise for_client(KeyError(f"Model {ref} not installed"))
        if self._read_manifest(hf_repo, shards[0]) is None:
            # Same cache recovery as the single-file path; follow the link so
            # the manifest records the content-hashed blob, not the link, and pass
            # the snapshot path so the shard accounting is recovered too.
            self._reregister_from_cache(
                hf_repo, shards[0], repo_blob_entry(first_shard), snapshot_path=first_shard
            )
        return first_shard

    def _resolve_repo_only(self, hf_repo: str) -> Path:
        """Resolve a bare ``<org>/<repo>`` ref to the GGUF of that repo on disk.

        Older builds persisted bare repo refs for the chat / embedding model.
        Prefers a current-format manifest under the repo; otherwise asks
        ``huggingface_hub`` what GGUFs the cache holds for the repo and returns
        the first one (alphabetical for determinism if more than one quant is
        installed).
        """
        manifest_dir = self._manifests_dir / repo_to_dir(hf_repo)
        if manifest_dir.is_dir():
            for mf in _manifest_files(manifest_dir):
                manifest = self._load_manifest_file(mf)
                if manifest is None or manifest.format != ModelFormat.GGUF:
                    continue
                backing = self._manifest_backing_file(manifest)
                if backing is not None:
                    return backing
        for filename in sorted(self._cached_gguf_names(hf_repo)):
            shards = split_shard_filenames(filename)
            if len(shards) > 1:
                # A split set in the cache: skip its non-first shards and resolve
                # the whole set from shard 1 so we hand back the snapshot symlink
                # (siblings co-located, loadable) with shard accounting, not
                # shard 1's blob as an unloadable single file.
                if filename != shards[0]:
                    continue
                with contextlib.suppress(KeyError):
                    return self._resolve_split(
                        format_native_gguf_ref(hf_repo, filename), hf_repo, shards
                    )
                continue
            recovered = self._find_cached_gguf(hf_repo, filename)
            if recovered is not None:
                self._reregister_from_cache(hf_repo, filename, recovered)
                return recovered
        raise for_client(KeyError(f"Model {hf_repo} not installed"))

    def _cached_gguf_names(self, hf_repo: str) -> set[str]:
        """``.gguf`` filenames the HuggingFace cache holds for *hf_repo*."""
        if not self._root.is_dir():
            return set()
        from huggingface_hub import scan_cache_dir

        info = scan_cache_dir(self._root)
        return {
            f.file_name
            for repo in info.repos
            if repo.repo_id == hf_repo
            for rev in repo.revisions
            for f in rev.files
            if is_gguf_filename(f.file_name)
        }

    def _snapshot_gguf_path(self, hf_repo: str, gguf_filename: str) -> Path | None:
        """Return the snapshot *symlink* path for a cached GGUF, or None.

        Returns the symlink, not the blob, so a split GGUF loads from a dir where
        its sibling shards are co-located under their real names.
        """
        candidate = cached_file_path(hf_repo, gguf_filename, self._root)
        if candidate is None:  # no exact repo-relative match: locate the basename instead
            snapshots = self._repo_cache_dir(hf_repo) / "snapshots"
            if snapshots.is_dir():
                basename = Path(gguf_filename).name
                # Several cached revisions can hold the basename; prefer the most
                # recently materialized one over an arbitrary lexicographic pick.
                candidate = max(
                    snapshots.rglob(basename), key=lambda p: p.lstat().st_mtime, default=None
                )
        if candidate is None:
            return None
        try:
            validate_path_within(candidate.resolve(), self._root)
        except (ValueError, RuntimeError):  # Python before 3.13 raises RuntimeError for a link loop
            return None
        return candidate

    def _find_cached_gguf(self, hf_repo: str, gguf_filename: str) -> Path | None:
        """Return the cached blob path for ``hf_repo``/``gguf_filename``, or None.

        Locates the snapshot symlink (subdir-aware) and follows it to the blob
        in the repo folder, bounded to the cache directory. The repo folder holds
        the ``snapshots/`` tree, where the engine looks for the vision projector.
        """
        symlink = self._snapshot_gguf_path(hf_repo, gguf_filename)
        return repo_blob_entry(symlink) if symlink is not None else None

    def _split_shards_present(self, hf_repo: str, gguf_filename: str) -> bool:
        """True unless *gguf_filename* is a split GGUF missing one of its shards.

        A single-file GGUF is always present here. For a split set
        (``<base>-0000N-of-0000M.gguf``) every shard must be cached, since
        llama.cpp loads the whole set from the first shard but needs them all.
        """
        shards = split_shard_filenames(gguf_filename)
        if len(shards) == 1:
            return True
        return all(self._find_cached_gguf(hf_repo, shard) is not None for shard in shards)

    def shard_paths(self, ref: str) -> list[Path]:
        """On-disk paths of *ref*'s GGUF shards that exist next to its resolved path.

        A split GGUF resolves to its first shard's snapshot symlink with the
        siblings co-located, so every shard is returned; a single-file GGUF
        resolves to its content-hashed blob, where no sibling exists under the
        real filename. Raises ``KeyError`` / ``ValueError`` like :meth:`resolve`.
        """
        first = self.resolve(ref)
        _repo, filename = parse_hf_ref(ref)
        candidates = (
            first.parent / Path(shard).name for shard in split_shard_filenames(Path(filename).name)
        )
        return [path for path in candidates if path.exists()]

    def _reregister_from_cache(
        self,
        hf_repo: str,
        gguf_filename: str,
        blob_path: Path,
        snapshot_path: Path | None = None,
    ) -> None:
        """Best-effort manifest write for a cache-recovered model so listings see it.

        *snapshot_path* is the first shard's snapshot path (siblings co-located);
        when given, the split-shard accounting is recovered too, so a cache-only
        split GGUF still frees every shard and reports its full size.
        """
        ref = format_native_gguf_ref(hf_repo, gguf_filename)
        try:
            total_size, shard_blobs = (
                _shard_accounting(snapshot_path) if snapshot_path is not None else (None, [])
            )
            self._write_manifest(
                ModelManifest(
                    hf_repo=hf_repo,
                    gguf_filename=gguf_filename,
                    size_bytes=blob_path.stat().st_size,
                    task=ModelTask.CHAT,
                    downloaded_at=datetime.now(UTC).isoformat(),
                    # Only a file under blobs/ is named by its sha; a symlink-less
                    # snapshot file is not, so no digest is recorded for it.
                    blob=_cache_blob_name(blob_path),
                    total_size_bytes=total_size,
                    shard_blobs=shard_blobs,
                    format=ModelFormat.GGUF,
                )
            )
            log.info("Recovered manifest for %s from the model cache", ref)
        except Exception:  # cache-warming write; the resolve already returned a path
            log.debug("Could not re-register %s from the model cache", ref, exc_info=True)

    def has_vision_projector(self, ref: str) -> bool:
        """True when *ref* is installed as a vision model.

        A GGUF is one when an mmproj projector sits beside its weights; the
        lookup walks the HF cache layout, so a content-hashed blob path works.
        A model folder is one when its ``config.json`` has a ``vision_config``
        and an installed engine loads its format for the vision role.
        The vision picker and the vision-role check both ask this question.
        """
        try:
            path = self.resolve(ref)
            if not gguf_meta.needs_sidecar_projector(path):
                served = bool(loadable_refs([ref], WorkerRole.VISION))
                return served and gguf_meta.declares_vision_config(path)
            gguf_meta.find_mmproj_for_model(path)
        except (KeyError, ValueError, ProviderError):
            return False
        return True

    def is_installed(self, ref: str) -> bool:
        """Return True if a model is installed and its blob is present."""
        try:
            self.resolve(ref)
            return True
        except (KeyError, ValueError):
            return False

    def has_manifest(self, ref: str) -> bool:
        """True when a manifest, not only a cached blob, records *ref*.

        ``is_installed`` also answers True for a GGUF found in the HF cache,
        which the model list does not show until a manifest exists.
        """
        ref = canonical_ref(ref)
        if is_bare_hf_repo(ref) and model_format(ref) is ModelFormat.GGUF:
            return self.installed_ref_for_repo(ref) is not None
        return self.get_manifest(ref) is not None

    def install(
        self,
        hf_repo: str,
        gguf_filename: str,
        source_path: Path,
        manifest: ModelManifest,
    ) -> Path:
        """Write a manifest, copying *source_path* into the HF cache if needed."""
        blobs_dir = self._repo_cache_dir(hf_repo) / "blobs"
        digest = _named_digest(source_path)
        if digest is None or not (blobs_dir / digest).exists():
            blobs_dir.mkdir(parents=True, exist_ok=True)
            # The name comes from the bytes copied, not from a separate read.
            digest = _copy_atomic(source_path, blobs_dir)
        blob_path = blobs_dir / digest

        updated = ModelManifest(
            hf_repo=hf_repo,
            gguf_filename=gguf_filename,
            # Record the size install actually wrote, not the caller's claim,
            # so the on-disk size check has a trustworthy reference.
            size_bytes=blob_path.stat().st_size,
            task=manifest.task,
            downloaded_at=manifest.downloaded_at,
            blob=digest,
            # Carry the split-shard accounting through unchanged (computed by the
            # caller from the full shard set); install only rewrites the primary.
            total_size_bytes=manifest.total_size_bytes,
            shard_blobs=manifest.shard_blobs,
            format=manifest.format,
        )
        self._write_manifest(updated)
        return blob_path

    def remove(self, ref: str) -> RemovedModel | None:
        """Remove the model *ref* names and the files only it uses; None when not installed.

        A file that another installed model or revision links to stays. The
        manifest goes last: ``ModelRemoveError`` leaves the model installed, so a
        second removal finishes the work.
        """
        try:
            return self._remove(ref)
        except OSError as exc:
            raise removal_refusal(ref, exc.filename, exc.strerror or str(exc)) from exc

    def installed_removal_ref(self, ref: str) -> str:
        """The ref a removal of *ref* acts on; ``ValueError`` when a bare repo names several.

        A bare repo counts the models of every format, and a typed ``#gguf`` GGUF only.
        """
        typed = names_gguf(ref)
        ref = self.installed_ref(canonical_ref(ref))
        if not (is_bare_hf_repo(ref) and model_format(ref) is ModelFormat.GGUF):
            return ref
        counted = (ModelFormat.GGUF,) if typed else tuple(ModelFormat)
        held = sorted(
            m.ref
            for m in self._repo_manifests(ref)
            if m.format in counted and self._blob_present(m)
        )
        if len(held) > 1:
            names = ", ".join(held)
            raise for_client(
                ValueError(f"{ref} holds several models: {names}. Remove one by its full name.")
            )
        if held:
            return held[0]
        # The suffix stays, so that a second resolution does not count every format.
        return f"{ref}{FORMAT_SEPARATOR}{ModelFormat.GGUF}" if typed else ref

    def _remove(self, ref: str) -> RemovedModel | None:
        ref = self.installed_removal_ref(ref)
        try:
            parsed = parse_model_ref(ref)
            if parsed.format is ModelFormat.XDNA:
                return RemovedModel(0) if self._remove_ticket(parsed.hf_repo) else None
            hf_repo, gguf_filename, fmt = _ref_key(ref)
        except ValueError:
            return None
        manifest_path = self._manifest_path(hf_repo, gguf_filename, fmt)
        # The guard makes a lock folder, which a ref that is not installed must not leave.
        if not manifest_path.is_file():
            return None
        # huggingface_hub resolves the cache folder, so an absolute link names the resolved path.
        repo_dir = self._root.resolve() / self._repo_cache_dir(hf_repo).name
        with removal_guard(repo_dir.parent, repo_dir.name):
            # Ask before any manifest read: a pull that has ended by now wrote its manifest.
            downloading = repo_is_downloading(repo_dir)
            manifest = self._read_manifest(hf_repo, gguf_filename, fmt)
            if manifest is None:
                return None
            removed = self._delete_files(manifest, repo_dir, downloading)
            _drop_manifest(manifest_path)
        log.info("Removed model %s", ref)
        return removed

    def _delete_files(
        self, manifest: ModelManifest, repo_dir: Path, downloading: bool
    ) -> RemovedModel:
        """Delete the files that lilbee may delete and that only *manifest* uses."""
        own_dir = self._repo_cache_dir(manifest.hf_repo)
        siblings = [
            m
            for m in self._repo_manifests(manifest.hf_repo)
            if m.ref != manifest.ref and _same_folder(self._repo_cache_dir(m.hf_repo), own_dir)
        ]
        plan = self._deletion_plan(manifest, siblings, repo_dir, downloading)
        freed = plan.execute(manifest.ref)
        drop_spent_record(repo_dir)
        return RemovedModel(freed, plan.unrecorded)

    def _deletion_plan(
        self,
        manifest: ModelManifest,
        siblings: list[ModelManifest],
        repo_dir: Path,
        downloading: bool,
    ) -> DeletionPlan:
        """The deletable files that *manifest* uses and no other model needs.

        Every other file of the model stays, and the plan names it.
        """
        listings = _snapshot_listings(repo_dir)
        entries = [path for listing in listings for path in listing.values()]
        # A projector serves every GGUF model of the folder, so a running download needs it.
        shared = downloading or any(m.format == ModelFormat.GGUF for m in siblings)
        owned = [
            li[name] for li in listings for name in _owned_names(manifest, siblings, li, shared)
        ]
        ours = self._deletable(manifest, siblings, repo_dir, owned, entries)
        doomed = [path for path in owned if path in ours]
        kept = [path for path in entries if path not in doomed]
        blobs = _unused_blobs(manifest, siblings, repo_dir, doomed, kept)
        linked = {repo_blob_entry(p) for p in doomed if p.is_symlink()}
        flat = repo_dir / _BLOBS_DIR
        freed = [b for b in blobs if b in ours or (b.parent == flat and b in linked)]
        unrecorded = {*owned, *blobs} - {*doomed, *freed}
        # A link alone does not show where the bytes are, so each path behind it is named.
        behind = {path for entry in unrecorded for path in link_chain(entry)}
        left = tuple(sorted(str(path) for path in behind if os.path.lexists(path)))
        return DeletionPlan(repo_dir.parent, repo_dir, tuple(doomed), tuple(freed), left)

    def _deletable(
        self,
        manifest: ModelManifest,
        siblings: list[ModelManifest],
        repo_dir: Path,
        owned: list[Path],
        entries: list[Path],
    ) -> set[Path]:
        """Every file that lilbee may delete for *manifest*; no other code decides it.

        *owned* are the snapshot *entries* that *manifest* uses. A GGUF model that no
        download record names comes from lilbee 0.6.90, which kept no record.
        """
        try:
            for folder in (repo_dir, repo_dir / _BLOBS_DIR):
                validate_path_within(folder, self._root)
        except ValueError:
            log.warning("Refusing to remove cache outside models_dir: %s", repo_dir)
            return set()
        blobs = _digest_blobs(manifest, repo_dir)
        # The cache library writes no nested file there, so 0.6.90 made each nested copy.
        nested = {b for b in blobs if b.parent.name != _BLOBS_DIR and _is_plain(b)}
        ours = transferred_files(repo_dir) | nested
        weights = [p for p in owned if p.name in _shard_basenames(manifest)]
        if manifest.format != ModelFormat.GGUF or is_recorded(repo_dir, [*weights, *blobs]):
            return ours
        if is_own_models_dir(self._root):
            return ours | self._older_files(manifest, siblings, repo_dir, owned, entries)
        # Elsewhere a flat blob is a copy of lilbee only with its source, a plain file, beside it.
        sizes = {p.stat().st_size for p in weights if _is_plain(p)}
        return ours | {b for b in blobs if _is_plain(b) and b.stat().st_size in sizes}

    def _older_files(
        self,
        manifest: ModelManifest,
        siblings: list[ModelManifest],
        repo_dir: Path,
        owned: list[Path],
        entries: list[Path],
    ) -> set[Path]:
        """What goes of a 0.6.90 model in lilbee's own folder: never a file that 0.6.90 kept."""
        shards = split_shard_filenames(manifest.gguf_filename)
        picks = [self._picked_entry(manifest.hf_repo, shard) for shard in shards]
        blobs = _digest_blobs(manifest, repo_dir)
        if not manifest.shard_blobs:
            blobs |= _picked_shard_blobs(repo_dir, picks)
        reached = [p for p in owned if _is_reached_directly(p) and not is_recorded(repo_dir, [p])]
        links = [p for p in reached if p.is_symlink() and repo_blob_entry(p) in blobs]
        others = [p for p in entries if p not in links]
        free = _unused_blobs(manifest, siblings, repo_dir, links, others)
        # Without its blob a link is dead. With it, only the entry that 0.6.90 deleted goes.
        gone = {p for p in links if p in picks or repo_blob_entry(p) in free}
        for shard, pick in zip(shards, picks, strict=True):
            if pick is None or pick not in reached or not _is_plain(pick):
                continue
            if _holds_shard(manifest, shard, repo_dir, pick):
                gone.add(pick)
        projectors = [p for p in reached if p.name not in _shard_basenames(manifest)]
        for path in projectors:
            if _is_plain(path) or _is_digest_blob(repo_dir, repo_blob_entry(path)):
                gone.add(path)
        return gone | blobs

    def _picked_entry(self, hf_repo: str, filename: str) -> Path | None:
        """The snapshot entry that lilbee 0.6.90 deletes for *filename*, by its resolved folder.

        It is the entry of the revision in ``refs/main``, else the newest one of that name.
        """
        entry = self._snapshot_gguf_path(hf_repo, filename)
        return None if entry is None else entry.parent.resolve() / entry.name

    def list_installed(self) -> list[ModelManifest]:
        """Return manifests for models whose blob is fully present on disk.

        A manifest with a null blob field or a missing blob file is the
        residue of a canceled or partial download. Surfacing it would
        let the picker offer an unusable selection, so the read filter
        lives here at the source instead of in every UI caller.

        An absent manifest tree is an empty list. A tree that is present but
        cannot be read raises ``OSError``, because "unknown" is not "none".
        """
        manifests = self._list_file_manifests()
        for ticket in ticket_paths(self._root):
            manifest = self._ticket_manifest(ticket)
            if manifest is None:
                log.warning("Ticket %s is unreadable. Pull the model again.", ticket)
            else:
                manifests.append(manifest)
        return manifests

    def _list_file_manifests(self) -> list[ModelManifest]:
        """The installed models that have a manifest file and blobs on disk."""
        manifests: list[ModelManifest] = []
        try:
            repo_dirs = sorted(self._manifests_dir.iterdir())
        except FileNotFoundError:
            return manifests
        for repo_dir in repo_dirs:
            if not repo_dir.is_dir():
                continue
            for tag_file in _manifest_files(repo_dir):
                manifest = self._load_manifest_file(tag_file)
                if manifest is not None and self._blob_present(manifest):
                    manifests.append(manifest)
        return manifests

    def _blob_present(self, manifest: ModelManifest) -> bool:
        """True iff *manifest*'s bytes are on disk with a matching size."""
        return self._manifest_backing_file(manifest) is not None

    def _manifest_backing_file(self, manifest: ModelManifest) -> Path | None:
        """The on-disk file holding *manifest*'s bytes, or None if absent/truncated.

        Normally the content-hashed blob; on a cache without symlinks (the
        Windows default) the bytes live at the snapshot path, so that is the
        fallback. ``resolve`` and ``list_installed`` must both gate on this
        one predicate, or installed-ness disagrees between ``pull`` and ``ask``.
        """
        if manifest.blob is not None:
            blob_file = self._repo_cache_dir(manifest.hf_repo) / "blobs" / manifest.blob
            if _blob_size_matches(blob_file, manifest.size_bytes):
                return blob_file
        recovered = self._find_cached_gguf(manifest.hf_repo, manifest.gguf_filename)
        if recovered is not None and _blob_size_matches(recovered, manifest.size_bytes):
            return recovered
        return None

    def get_manifest(self, ref: str) -> ModelManifest | None:
        """Return the manifest for *ref* or None if not installed."""
        ref = self.installed_ref(ref)
        try:
            parsed = parse_model_ref(ref)
            if parsed.format is ModelFormat.XDNA:
                return self._ticket_manifest(ticket_path(self._root, parsed.hf_repo))
            hf_repo, gguf_filename, fmt = _ref_key(ref)
        except ValueError:
            return None
        return self._read_manifest(hf_repo, gguf_filename, fmt)

    def installed_ref_for_repo(self, hf_repo: str) -> str | None:
        """Full ``<repo>/<file>.gguf`` ref of an installed quant of *hf_repo*, or None.

        The exact spelling of the repo comes before another letter case, then the
        alphabetical-first quant, matching ``_resolve_repo_only``'s determinism.
        """
        ggufs = (m.ref for m in self.list_installed() if m.format == ModelFormat.GGUF)
        return first_file_ref(hf_repo, ggufs)

    def _manifest_path(
        self, hf_repo: str, gguf_filename: str, fmt: ModelFormat = ModelFormat.GGUF
    ) -> Path:
        repo = _validate_hf_repo(hf_repo)
        if fmt == ModelFormat.GGUF:
            name = f"{_validate_gguf_filename(gguf_filename)}.json"
        else:
            name = f"{fmt.value}.json"
        path = self._manifests_dir / repo_to_dir(repo) / name
        validate_path_within(path, self._manifests_dir)
        return path

    def _read_manifest(
        self, hf_repo: str, gguf_filename: str, fmt: ModelFormat = ModelFormat.GGUF
    ) -> ModelManifest | None:
        return self._load_manifest_file(self._manifest_path(hf_repo, gguf_filename, fmt))

    def _write_manifest(self, manifest: ModelManifest) -> None:
        _validate_gguf_filename(manifest.gguf_filename, manifest.format)
        path = self._manifest_path(manifest.hf_repo, manifest.gguf_filename, manifest.format)
        path.parent.mkdir(parents=True, exist_ok=True)
        fields = asdict(manifest)
        if manifest.format == ModelFormat.GGUF:
            del fields["format"]
        data = json.dumps(fields, indent=2)
        tmp_path: str | None = None
        try:
            with tempfile.NamedTemporaryFile(
                dir=path.parent, suffix=".tmp", mode="w", encoding="utf-8", delete=False
            ) as tmp:
                tmp_path = tmp.name
                tmp.write(data)
            replace_past_sharing_refusal(tmp_path, path)
        except BaseException:
            if tmp_path is not None:
                Path(tmp_path).unlink(missing_ok=True)
            raise

    def _apply_header(self, manifest: ModelManifest) -> ModelManifest:
        """Set the job that the installed GGUF header states."""
        if manifest.format is not ModelFormat.GGUF:
            return manifest
        path = self._manifest_backing_file(manifest)
        if path is None:
            return manifest
        header = local_header(path)
        if not header.is_model or is_drafter_file(header, path.name):
            manifest.task = None
            return manifest
        meta = gguf_meta.read_gguf_metadata(path, install=False) or {}
        manifest.task = _header_task(meta, manifest.task)
        return manifest

    def _load_manifest_file(self, path: Path) -> ModelManifest | None:
        if not path.exists():
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, dict) and _is_unknown_format(data.get("format", ModelFormat.GGUF)):
                log.warning("Manifest uses a newer format than this lilbee reads: %s", path)
                return None
            return self._apply_header(ModelManifest(**data))
        # UnicodeDecodeError is a ValueError, not a JSONDecodeError.
        except (ValueError, TypeError, KeyError):
            log.warning("Corrupt manifest: %s", path)
            return None


_HF_SNAPSHOTS_DIR = "snapshots"
_BLOBS_DIR = "blobs"


def _is_unknown_format(value: object) -> bool:
    """True when *value* is a string naming no ``ModelFormat`` this lilbee knows."""
    return isinstance(value, str) and value not in [f.value for f in ModelFormat]


def _repo_relative_gguf_name(file_path: Path) -> str:
    """Recover the repo-relative GGUF filename, keeping any subdir prefix.

    HF caches a file at ``models--<repo>/snapshots/<rev>/[<subdir>/]<name>``. A
    subdir-quant giant (unsloth stores quants under e.g. ``Q4_K_M/``) must
    register under that subdir-relative name so its manifest key round-trips with
    the ref; ``file_path.name`` alone would drop the subdir. Falls back to the
    basename when the path is not under a snapshot revision dir.
    """
    parts = file_path.parts
    if _HF_SNAPSHOTS_DIR not in parts:
        return file_path.name
    rev_index = parts.index(_HF_SNAPSHOTS_DIR) + 1
    relative_parts = parts[rev_index + 1 :]
    return "/".join(relative_parts) if relative_parts else file_path.name


def _shard_accounting(first_shard_path: Path) -> tuple[int | None, list[str]]:
    """Total on-disk size and non-primary shard blob digests for a split GGUF.

    ``(None, [])`` for a single-file model. For a split GGUF, the sibling shards
    live next to the first shard; ``_blob_digest`` yields each shard's blob digest
    (the HF cache blob name, or a content hash in copy/non-symlink mode), so the
    shards are summed and the digests of shards 2..N collected for removal-time
    garbage collection.
    """
    shard_names = split_shard_filenames(first_shard_path.name)
    if len(shard_names) <= 1:
        return None, []
    total = 0
    shard_blobs: list[str] = []
    for index, name in enumerate(shard_names):
        shard_path = first_shard_path.with_name(name)
        if not shard_path.exists():
            continue
        total += shard_path.stat().st_size
        if index > 0:  # the primary blob is tracked separately as manifest.blob
            shard_blobs.append(_blob_digest(shard_path))
    return total, shard_blobs


def _snapshot_root(entry_path: Path) -> Path:
    """The ``snapshots/<revision>`` directory that holds *entry_path*."""
    parts = entry_path.parts
    return Path(*parts[: parts.index(_HF_SNAPSHOTS_DIR) + 2])


def _file_set_accounting(fmt: ModelFormat, entry_path: Path) -> tuple[int, list[str]]:
    """Total on-disk size and the blob digests of every file but the entry file.

    The selected file set sits in the snapshot directory the entry file lives in,
    so the set is the same selection a pull makes over that directory's listing.
    """
    root = _snapshot_root(entry_path)
    relative = {p.relative_to(root).as_posix(): p for p in root.rglob("*") if p.is_file()}
    entry_name = entry_path.relative_to(root).as_posix()
    total = 0
    shard_blobs: list[str] = []
    for name in select_files(fmt, relative):
        total += relative[name].stat().st_size
        if name != entry_name:
            shard_blobs.append(_blob_digest(relative[name]))
    return total, shard_blobs


def _manifest_file_names(manifest: ModelManifest, files: Iterable[str]) -> set[str]:
    """The names among *files* that *manifest* uses, found the way a pull selects them."""
    if manifest.format == ModelFormat.GGUF:
        return set(split_shard_filenames(manifest.gguf_filename)) & set(files)
    return set(select_files(manifest.format, files))


def _owned_names(
    manifest: ModelManifest,
    siblings: list[ModelManifest],
    listing: Iterable[str],
    projectors_shared: bool,
) -> set[str]:
    """The names of one revision that *manifest* uses and no sibling uses.

    The projectors belong to *manifest* unless *projectors_shared*.
    """
    present = set(listing)
    names = with_whole_sets(present)
    try:
        owned = _manifest_file_names(manifest, names) & present
        for sibling in siblings:
            owned -= _manifest_file_names(sibling, names)
    except ValueError:
        log.warning("Keeping the files of %s: they cannot be named", manifest.ref, exc_info=True)
        return set()
    if manifest.format != ModelFormat.GGUF:
        return owned
    # An older manifest can name a file without the folder the snapshot keeps it in.
    missing = set(split_shard_filenames(manifest.gguf_filename)) - present
    theirs = {name for m in siblings for name in split_shard_filenames(m.gguf_filename)}
    owned |= {
        name
        for name in present
        if Path(name).name in missing and not any(f"/{name}".endswith(f"/{n}") for n in theirs)
    }
    if not projectors_shared:
        owned |= {name for name in present if _is_projector(name)}
    return owned


def _drop_manifest(manifest_path: Path) -> None:
    """Delete *manifest_path*, and its folder when nothing else is in it."""
    manifest_path.unlink(missing_ok=True)
    folder = manifest_path.parent
    if folder.exists() and not any(folder.iterdir()):
        folder.rmdir()


def _same_folder(one: Path, other: Path) -> bool:
    """True when both paths name one folder, as two letter cases do on some file systems."""
    return one == other or (one.exists() and other.exists() and os.path.samefile(one, other))


def _files_and_links(folder: Path) -> Iterator[Path]:
    """Every file and link below *folder*; ``OSError`` when a folder there cannot be read."""
    for parent, folders, files in os.walk(folder, onerror=_reraise_walk_error):
        for path in (Path(parent, name) for name in [*folders, *files]):
            if path.is_symlink() or path.is_file():
                yield path


def _snapshot_listings(repo_dir: Path) -> list[dict[str, Path]]:
    """For each revision of *repo_dir*, its entries by their repo-relative names."""
    snapshots = repo_dir / _HF_SNAPSHOTS_DIR
    if not snapshots.is_dir():
        return []
    return [
        {p.relative_to(revision).as_posix(): p for p in _files_and_links(revision)}
        for revision in snapshots.iterdir()
        if revision.is_dir()
    ]


def _is_projector(name: str) -> bool:
    return fnmatch.fnmatch(Path(name).name, DEFAULT_MMPROJ_PATTERN)


def _shard_basenames(manifest: ModelManifest) -> set[str]:
    return {Path(shard).name for shard in split_shard_filenames(manifest.gguf_filename)}


def _is_plain(path: Path) -> bool:
    return path.is_file() and not path.is_symlink()


def _is_reached_directly(path: Path) -> bool:
    """True when no folder above *path*, a path below the resolved root, is a link or junction."""
    return path.parent.resolve() == path.parent


def _is_digest_blob(repo_dir: Path, blob: Path) -> bool:
    """True for ``blobs/<hash>`` or the ``blobs/<xx>/<hash>`` of 0.6.90, inside the models folder.

    A flat entry can be a link into the store that every repo of the cache shares.
    """
    flat = repo_dir / _BLOBS_DIR
    return (
        _SHA256_HEX.fullmatch(blob.name) is not None
        and blob.parent in (flat, flat / blob.name[:2])
        and os.path.lexists(blob)
        and _is_reached_directly(blob)
        and Path(os.path.realpath(blob)).is_relative_to(repo_dir.parent)
    )


def _digest_blobs(manifest: ModelManifest, repo_dir: Path) -> set[Path]:
    """The ``blobs/`` entries on disk that *manifest* names by digest."""
    names = [d for d in [manifest.blob, *manifest.shard_blobs] if d is not None]
    blobs = (repo_dir / _BLOBS_DIR / name for name in names)
    return {blob for blob in blobs if _is_digest_blob(repo_dir, blob)}


def _picked_shard_blobs(repo_dir: Path, picks: list[Path | None]) -> set[Path]:
    """The blobs behind the *picks* of the further shards that lie beside the first one."""
    first, *further = picks
    if first is None:
        return set()
    beside = [p for p in further if p is not None and p.parent == first.parent]
    blobs = {repo_blob_entry(p) for p in beside if p.is_symlink()}
    return {b for b in blobs if _is_digest_blob(repo_dir, b) and not is_recorded(repo_dir, [b])}


def _holds_shard(manifest: ModelManifest, shard: str, repo_dir: Path, entry: Path) -> bool:
    """True when *entry* has the full name of *shard*, or only its last part and its bytes."""
    name = "/".join(entry.relative_to(repo_dir / _HF_SNAPSHOTS_DIR).parts[1:])
    return name == shard or _sha256_file(entry) in [manifest.blob, *manifest.shard_blobs]


def _file_id(status: os.stat_result) -> tuple[int, int]:
    return status.st_dev, status.st_ino


def _linked_files(entries: Iterable[Path]) -> set[tuple[int, int]]:
    """The identity of each file that a link among *entries* opens, however the link spells it."""
    return {_file_id(p.stat()) for p in entries if p.is_symlink() and p.exists()}


def _unused_blobs(
    manifest: ModelManifest,
    siblings: list[ModelManifest],
    repo_dir: Path,
    doomed: list[Path],
    kept: list[Path],
) -> list[Path]:
    """The ``blobs/`` entries that only the *doomed* files and *manifest* use."""
    blobs_dir = repo_dir / _BLOBS_DIR

    def named(model: ModelManifest) -> list[Path]:
        return [blobs_dir / d for d in [model.blob, *model.shard_blobs] if d is not None]

    used = {repo_blob_entry(p) for p in kept if p.is_symlink()}
    used.update(blob for sibling in siblings for blob in named(sibling))
    held = _linked_files(kept)
    linked = [repo_blob_entry(p) for p in doomed if p.is_symlink()]
    unused = []
    for blob in dict.fromkeys([*linked, *named(manifest)]):
        if blobs_dir not in Path(os.path.normpath(blob)).parents:
            log.warning("Refusing to remove blob outside models_dir: %s", blob)
        elif blob not in used and os.path.lexists(blob) and _file_id(blob.lstat()) not in held:
            unused.append(blob)
    return unused


def _header_task(meta: dict[str, str], declared: ModelTask | None) -> ModelTask | None:
    """The job of a GGUF: a pooling type marks an embedder or reranker, else *declared*."""
    if declared != ModelTask.CHAT:
        return declared
    pooling = int(meta.get("pooling_type", _NO_POOLING))
    if pooling == _NO_POOLING:
        return declared
    return ModelTask.RERANK if pooling == _RANK_POOLING else ModelTask.EMBEDDING


def register_downloaded_model(entry: CatalogModel, file_path: Path) -> None:
    """Write a registry manifest for a freshly downloaded GGUF.

    A failed manifest write raises ``RuntimeError`` with a plain message. The
    model list reads manifests only, so a pull that reported success without one
    would leave a model that is installed but not listed.
    """
    registry = ModelRegistry(cfg.models_dir)
    gguf_filename = _repo_relative_gguf_name(file_path)
    if entry.format == ModelFormat.GGUF:
        total_size, shard_blobs = _shard_accounting(file_path)
    else:
        total_size, shard_blobs = _file_set_accounting(entry.format, file_path)
    manifest = ModelManifest(
        hf_repo=entry.hf_repo,
        gguf_filename=gguf_filename,
        size_bytes=file_path.stat().st_size,
        task=entry.task,
        downloaded_at=datetime.now(UTC).isoformat(),
        total_size_bytes=total_size,
        shard_blobs=shard_blobs,
        format=entry.format,
    )
    try:
        registry.install(entry.hf_repo, gguf_filename, file_path, manifest)
        log.info("Registered %s/%s in manifest", entry.hf_repo, gguf_filename)
    except OSError as exc:
        ref = format_native_gguf_ref(entry.hf_repo, gguf_filename)
        raise for_client(
            RuntimeError(
                f"{ref} downloaded, but lilbee cannot save its record in "
                f"{cfg.models_dir}: {exc}. Fix the folder permissions or free disk space, "
                "then pull again."
            ),
            f"{ref} downloaded, but lilbee cannot save its record. Fix the folder permissions or "
            "free disk space, then pull again.",
        ) from exc
