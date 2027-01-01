"""File discovery, classification, hashing, and source-path resolution."""

from __future__ import annotations

import hashlib
import logging
import os
import time
from collections.abc import Iterable, Iterator, Mapping
from enum import StrEnum
from functools import cache
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, NamedTuple

from lilbee.core import settings
from lilbee.core.config import CONFIG_FILE_NAME, active_config
from lilbee.core.config.defaults import LOG_DIR_NAME
from lilbee.core.project_state import STATE_FILE_NAME
from lilbee.core.security import PathTraversalError, validate_path_within
from lilbee.core.system import DiskSpelling, is_ignored_dir
from lilbee.data.extract.code_chunker import is_code_file
from lilbee.data.ingest.ignore import IgnoreRules
from lilbee.data.store.types import CitationRecord, SourceType
from lilbee.data.types import CODE_CONTENT_TYPE, IMAGE_CONTENT_TYPE, PDF_CONTENT_TYPE, ShardId
from lilbee.runtime.engine_lock import host_engine_dir, private_engine_dir
from lilbee.runtime.lock import SYNC_TURN_OWNER_NAME
from lilbee.runtime.shard_process import SHARDS_DIRNAME

if TYPE_CHECKING:
    from lilbee.core.config import Config
    from lilbee.data.store import Store

log = logging.getLogger(__name__)

_PDF_MIME = "application/pdf"

# Base MIME subtypes that name a container of other files.
_ARCHIVE_SUBTYPES = frozenset(
    {
        "7z-compressed",
        "bzip",
        "bzip2",
        "compress",
        "gtar",
        "gzip",
        "lzip",
        "lzma",
        "rar",
        "rar-compressed",
        "tar",
        "xz",
        "zip",
        "zip-compressed",
        "zstd",
    }
)
# Prefixes that mark a subtype as unregistered or vendor-specific, not part of its name.
_SUBTYPE_PREFIXES = ("x-", "vnd.", "prs.")


class ExclusionReason(StrEnum):
    """Why discovery refuses a file whose extension xberg could otherwise extract."""

    VECTOR_GRAPHIC = "vector graphic, not a document"
    NEEDS_TRANSCRIPTION = "audio or video, needs a transcription model lilbee does not run"


# Refusals the MIME type cannot express: image/svg+xml is a drawing, not a scan.
_DENIED_EXTENSIONS: dict[str, ExclusionReason] = {".svg": ExclusionReason.VECTOR_GRAPHIC}
# Refusals by MIME type: xberg errors on these without a transcription config.
_DENIED_MIME_PREFIXES: dict[str, ExclusionReason] = {
    "audio/": ExclusionReason.NEEDS_TRANSCRIPTION,
    "video/": ExclusionReason.NEEDS_TRANSCRIPTION,
}


def _content_type_for(ext: str, mime: str) -> str:
    """content_type for a xberg format: PDFs and images grouped, others keyed by extension."""
    if mime == _PDF_MIME:
        return PDF_CONTENT_TYPE
    if mime.startswith("image/"):
        return IMAGE_CONTENT_TYPE
    return ext.lstrip(".")


def _normalized_ext(extension: str) -> str:
    """A xberg format's extension as a lowercase suffix with its leading dot."""
    ext = extension.lower()
    return ext if ext.startswith(".") else f".{ext}"


def _is_archive_mime(mime: str) -> bool:
    """Whether the base subtype of *mime* names an archive.

    ``application/epub+zip`` reads as ``epub``; ``application/x-tar`` reads as ``tar``.
    """
    subtype = mime.partition("/")[2].partition("+")[0].strip().lower()
    for prefix in _SUBTYPE_PREFIXES:
        subtype = subtype.removeprefix(prefix)
    return subtype in _ARCHIVE_SUBTYPES


def _denied_mime_reason(mime: str) -> ExclusionReason | None:
    return next(
        (reason for prefix, reason in _DENIED_MIME_PREFIXES.items() if mime.startswith(prefix)),
        None,
    )


@cache
def excluded_extension_reasons() -> Mapping[str, ExclusionReason]:
    """Extension -> why discovery refuses it, for xberg formats lilbee will not ingest."""
    from xberg import list_supported_formats

    refused = dict(_DENIED_EXTENSIONS)
    for fmt in list_supported_formats():
        reason = _denied_mime_reason(fmt.mime_type)
        if reason is not None:
            refused[_normalized_ext(fmt.extension)] = reason
    return MappingProxyType(refused)


@cache
def archive_content_types() -> frozenset[str]:
    """content_types of the containers whose members ingest as their own sources.

    Found by the MIME type xberg reports, so ``application/epub+zip`` stays a book.
    """
    from xberg import list_supported_formats

    return frozenset(
        _content_type_for(_normalized_ext(fmt.extension), fmt.mime_type)
        for fmt in list_supported_formats()
        if _is_archive_mime(fmt.mime_type)
    )


@cache
def supported_extension_map() -> dict[str, str]:
    """Extension -> content_type for every format lilbee ingests.

    Built from ``xberg.list_supported_formats()`` so lilbee covers the full set
    without a hand-maintained list, minus the formats ``excluded_extension_reasons``
    refuses. Source-code files are routed separately (their extensions are absent
    here), so ``classify_file`` falls through to the code path.
    """
    from xberg import list_supported_formats

    excluded = excluded_extension_reasons()
    out: dict[str, str] = {}
    for fmt in list_supported_formats():
        ext = _normalized_ext(fmt.extension)
        if ext not in excluded:
            out[ext] = _content_type_for(ext, fmt.mime_type)
    return out


# How often the discovery walk logs progress. The walk runs before the file count
# is known (it is what produces the count), so it cannot show an ETA; it just
# proves the run is alive. A large or NFS-backed tree can take minutes to walk,
# during which the plan pass has not started and nothing else logs.
_SCAN_LOG_INTERVAL_S = 10.0


class _ScanProgress:
    """Periodic progress for the pre-plan discovery walk.

    Emitted at warning level, not info: the default LILBEE_LOG_LEVEL is WARNING,
    so an info line would be filtered before any handler and a headless
    ``lilbee sync`` would show nothing while the tree is walked. Interval-gated,
    so a fast walk (the common case) stays silent -- the first line appears only
    once the walk has run longer than the interval.
    """

    def __init__(self) -> None:
        self._examined = 0
        self._matched = 0
        self._started = time.monotonic()
        self._last = self._started
        self.unreadable: list[str] = []

    def could_not_open(self, error: OSError) -> None:
        """Record a folder the walk could not list, so the result can name it."""
        self.unreadable.append(str(error.filename))

    def tick(self, *, matched: bool) -> None:
        self._examined += 1
        if matched:
            self._matched += 1
        now = time.monotonic()
        if now - self._last < _SCAN_LOG_INTERVAL_S:
            return
        self._last = now
        elapsed = now - self._started
        rate = self._examined / elapsed if elapsed > 0 else 0.0
        log.warning(
            "Scanning for files: examined %d, matched %d (%.0f files/s, %.0fs elapsed)",
            self._examined,
            self._matched,
            rate,
            elapsed,
        )


def file_hash(path: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def classify_file(path: Path) -> str | None:
    """Classify a file by extension: a xberg content_type, "code", or None.

    Ingestable xberg formats win; source code (not in xberg's set) routes to the
    code chunker; a refused container and anything else is unsupported.
    """
    doc_type = supported_extension_map().get(path.suffix.lower())
    if doc_type is not None:
        return doc_type
    if is_code_file(path):
        return CODE_CONTENT_TYPE
    return None


def resolve_source_path(filename: str) -> Path:
    """Map a stored source key back to the file it tracks on disk.

    A key's first segment is a registered root label when ``add`` recorded that
    root; the file then lives at ``linked_roots[label]/<rest>`` (or at the root
    itself for a single-file root, where there is no rest). Every other key
    belongs to a file lilbee owns under ``documents_dir`` and resolves there.
    The path is returned whether or not it still exists: a source whose file was
    moved or deleted keeps its index entry, and the dead path surfaces only when
    something tries to open it.

    A registered label owns its whole key namespace: if an owned ``documents_dir``
    subtree of the same top-level name is created after the root is registered,
    its files resolve to the root, not the owned copy. ``discover_files`` walks
    the root after the owned tree and so keys the same file identically, keeping
    resolution and discovery in agreement; ``add`` blocks the reverse collision
    (registering a label that shadows an existing owned entry).
    """
    config = active_config()
    settings.refresh_registry(config)
    first, _, rest = filename.partition("/")
    root = config.linked_roots.get(first)
    if root is not None:
        base = Path(root)
        return base / rest if rest else base
    return config.documents_dir / filename


def resolve_source_root(filename: str) -> tuple[Path, Path] | None:
    """The walked root and the resolved path for *filename*, or None if none walks it.

    Pairs a source key with the base its patterns are written relative to, so the
    index can be reconciled against ``.lilbeeignore`` without a second walk. A
    single-file root is the file the user named, never a tree, so nothing walks
    it and no pattern applies.
    """
    config = active_config()
    settings.refresh_registry(config)
    first, _, rest = filename.partition("/")
    root = config.linked_roots.get(first)
    if root is None:
        return config.documents_dir, config.documents_dir / filename
    if not rest:
        return None
    base = Path(root)
    return base, base / rest


def _within_roots(resolved: Path) -> bool:
    """Whether the resolved path is a document root or lies inside one."""
    config = active_config()
    roots = [
        config.documents_dir.resolve(),
        *(Path(root).resolve() for root in config.linked_roots.values()),
    ]
    return any(resolved.is_relative_to(root) for root in roots)


def path_within_roots(resolved: Path) -> bool:
    """Whether the resolved path lies inside ``documents_dir`` or a registered root."""
    with settings.fresh_registry_pinned(active_config()):
        return _within_roots(resolved)


def resolve_source_path_checked(filename: str, *, must_exist: bool = False) -> Path | None:
    """Resolve *filename*, returning None if it escapes its owning root.

    With *must_exist*, a path that is not on disk also gives None.

    Guards a surface that resolves a caller-supplied source key (the HTTP
    document-serving endpoint, the Sources link): a key with ``..`` that would
    climb out of ``documents_dir`` or a registered root is rejected. Keys
    produced by discovery never contain ``..``; this defends against a crafted
    request, not stored data.
    """
    with settings.fresh_registry_pinned(active_config()):
        resolved = _resolve_unless_looped(resolve_source_path(filename))
        inside = resolved is not None and _within_roots(resolved)
    if resolved is None or not inside or (must_exist and not resolved.exists()):
        return None
    return resolved


def wiki_page_paths(names: Iterable[str], store: Store, config: Config) -> dict[str, Path | None]:
    """Map each of *names* that a source row of the wiki type holds to its page path.

    A wiki page lives under the data root, not the documents folder, so the
    row's type picks the folder. The value is None when the path climbs out of
    the wiki folder. One store lookup serves all the names.
    """
    root = config.data_root
    wiki_root = root / config.wiki_dir
    paths: dict[str, Path | None] = {}
    for name in store.source_ids(names, SourceType.WIKI):
        try:
            paths[name] = validate_path_within(root / name, wiki_root)
        except PathTraversalError:
            paths[name] = None
    return paths


def cites_page(record: CitationRecord) -> bool:
    """Whether *record* cites a wiki page, not a document of the same name."""
    return record.get("source_type") == SourceType.WIKI


def cited_page_paths(
    records: Iterable[CitationRecord], store: Store, config: Config
) -> dict[str, Path | None]:
    """The page path of each source that a record of *records* cites as a wiki page."""
    names = {r["source_filename"] for r in records if cites_page(r)}
    return wiki_page_paths(names, store, config) if names else {}


def _resolve_unless_looped(path: Path) -> Path | None:
    """Resolve *path*, or return None when a symlink loop keeps it from resolving.

    Earlier Python versions raise on a loop. Python 3.13 returns a path that still holds
    the looped link, and a fully resolved path holds no link.
    """
    try:
        resolved = path.resolve(strict=False)
    except RuntimeError:
        return None
    if any(part.is_symlink() for part in (resolved, *resolved.parents)):
        return None
    return resolved


class ScannedFile(NamedTuple):
    """One file the corpus walk kept: its source key, its path, and why it is refused.

    ``excluded`` is None for a file that will be ingested.
    """

    key: str
    path: Path
    excluded: ExclusionReason | None = None


class CorpusScan(NamedTuple):
    """One walk's outcome: the files to ingest, the refused ones, the folders it could not open."""

    files: dict[str, Path]
    excluded: dict[str, ExclusionReason]
    unreadable: tuple[str, ...] = ()


def _scan_entry(path: Path, key: str) -> ScannedFile | None:
    """The walk's verdict for one file, or None when nothing here can be ingested."""
    reason = excluded_extension_reasons().get(path.suffix.lower())
    if reason is not None:
        return ScannedFile(key, path, reason)
    if classify_file(path) is None:
        return None
    return ScannedFile(key, path)


def _walk_root(
    base: Path,
    label: str | None,
    ignore_dirs: frozenset[str],
    progress: _ScanProgress,
    rules: IgnoreRules,
    claimed: frozenset[Path],
) -> Iterator[ScannedFile]:
    """Yield the files under *base* lilbee knows, keyed relative to it (prefixed by *label*).

    A refused format is yielded with its reason; an unknown format is left out.
    A path in *claimed* is left out: it holds lilbee's own files, or it is another
    registered root, whose own entry walks it, so no file has two keys.

    Symlinks are not followed (``followlinks=False``): each root is walked as the
    real tree it names, so there is no traversal loop and no path can escape the
    root it was registered under.

    A directory ``.lilbeeignore`` excludes is pruned rather than filtered per
    file, so an excluded tree costs nothing to skip and no pattern beneath it can
    re-include a file -- git's rule, holding here because the walk never descends.
    """
    walk = os.walk(base, topdown=True, onerror=progress.could_not_open, followlinks=False)
    for root, dirs, filenames in walk:
        here = Path(root)
        dirs[:] = [
            d
            for d in dirs
            if not is_ignored_dir(d, ignore_dirs)
            and not (claimed and here / d in claimed)
            and not rules.excludes_entry(here / d, base=base, is_dir=True)
        ]
        for fname in filenames:
            if fname.startswith("."):
                continue
            path = here / fname
            if claimed and path in claimed:
                continue
            if rules.excludes_entry(path, base=base, is_dir=False):
                progress.tick(matched=False)
                continue
            rel = path.relative_to(base).as_posix()
            entry = _scan_entry(path, f"{label}/{rel}" if label else rel)
            # tick per file visited, not per match: a skip-heavy tree still walks
            # slowly and must still show a heartbeat.
            progress.tick(matched=entry is not None and entry.excluded is None)
            if entry is not None:
                yield entry


def walk_reaches(base: Path, target: Path, rules: IgnoreRules, spelling: DiskSpelling) -> bool:
    """Whether the walk of *base* reaches *target*, a file or a directory below it.

    Applies the checks ``_walk_root`` makes on the way down: a pruned directory
    name, a dot-file, lilbee's own files, and what ``.lilbeeignore`` excludes. A
    path that does not exist is read as a directory. *spelling* reads each folder
    one time for all the calls that share it.
    """
    config = active_config()
    own_paths = _roots_below(base, _own_paths(config.data_root), spelling)
    if any(target.is_relative_to(own) for own in own_paths):
        return False
    ignore_dirs = config.ignore_dirs
    is_file = target.is_file()
    parts = target.relative_to(base).parts
    current = base
    for index, part in enumerate(parts, start=1):
        current = current / part
        is_dir = not (is_file and index == len(parts))
        hidden = is_ignored_dir(part, ignore_dirs) if is_dir else part.startswith(".")
        if hidden or rules.excludes_entry(current, base=base, is_dir=is_dir):
            return False
    return True


def _own_paths(corpus_root: Path) -> list[str]:
    """The index, engine, settings, state and log paths of the library at *corpus_root*.

    A fan-out worker has a data root and an engine folder of its own, so the paths
    come from the library's root and the host, the same in every process.
    """
    names = (CONFIG_FILE_NAME, STATE_FILE_NAME, SYNC_TURN_OWNER_NAME)
    folders = (SHARDS_DIRNAME, LOG_DIR_NAME)
    engines = (host_engine_dir(), private_engine_dir(corpus_root))
    in_root = (corpus_root / name for name in (*names, *folders))
    return [str(path) for path in (active_config().data_dir, *engines, *in_root)]


def _roots_below(base: Path, roots: Iterable[str], spelling: DiskSpelling) -> frozenset[Path]:
    """Each of *roots* that lies below *base*, as the path the walk of *base* meets it at."""
    top = spelling.of(base)
    return frozenset(
        base / path.relative_to(top)
        for path in (spelling.of(Path(root)) for root in roots)
        if path != top and path.is_relative_to(top)
    )


def _walk_corpus(
    corpus_root: Path,
    rules: IgnoreRules | None = None,
    progress: _ScanProgress | None = None,
) -> Iterator[ScannedFile]:
    """Yield every file lilbee knows in the owned tree and in each registered root.

    A single-file root is the file the user named at ``add`` time, so no ignore
    pattern is consulted for it: naming a file is a stronger statement than a
    pattern that would have swept it up. A root below another root is walked by
    its own entry alone. *corpus_root* is the data root of the library.
    """
    config = active_config()
    progress = progress if progress is not None else _ScanProgress()
    rules = rules if rules is not None else IgnoreRules.for_corpus(corpus_root)
    spelling = DiskSpelling()
    own = _own_paths(corpus_root)
    left_out = [*config.linked_roots.values(), *own]
    if config.documents_dir.exists():
        claimed = _roots_below(config.documents_dir, own, spelling)
        yield from _walk_root(
            config.documents_dir, None, config.ignore_dirs, progress, rules, claimed
        )
    for label, root in config.linked_roots.items():
        root_path = Path(root)
        if root_path.is_dir():
            claimed = _roots_below(root_path, left_out, spelling)
            yield from _walk_root(root_path, label, config.ignore_dirs, progress, rules, claimed)
        elif root_path.is_file() and (entry := _scan_entry(root_path, label)) is not None:
            yield entry


def _as_scan(entries: Iterable[ScannedFile], progress: _ScanProgress) -> CorpusScan:
    """Split walked entries into the files to ingest and the refused ones."""
    files: dict[str, Path] = {}
    excluded: dict[str, ExclusionReason] = {}
    for entry in entries:
        if entry.excluded is not None:
            excluded[entry.key] = entry.excluded
        else:
            files[entry.key] = entry.path
    return CorpusScan(files, excluded, tuple(progress.unreadable))


def discover_corpus(shard: ShardId | None = None, rules: IgnoreRules | None = None) -> CorpusScan:
    """Scan the owned documents dir and every registered root into a :class:`CorpusScan`.

    A refused file (see ``excluded_extension_reasons``) lands in ``excluded``, not ``files``.
    """
    corpus_root = active_config().data_root if shard is None else shard.corpus_root
    progress = _ScanProgress()
    entries = _walk_corpus(corpus_root, rules, progress)
    return _as_scan((e for e in entries if shard is None or shard.owns(e.key)), progress)


def discover_dir(directory: Path) -> CorpusScan:
    """Scan *directory* as ``add`` would walk it, with the ``.lilbeeignore`` rules applied."""
    config = active_config()
    rules = IgnoreRules.for_corpus(config.data_root)
    ignore_dirs = config.ignore_dirs
    progress = _ScanProgress()
    claimed = _roots_below(directory, _own_paths(config.data_root), DiskSpelling())
    entries = _walk_root(directory, None, ignore_dirs, progress, rules, claimed)
    return _as_scan(entries, progress)


def discover_files(
    shard: ShardId | None = None, rules: IgnoreRules | None = None
) -> dict[str, Path]:
    """Scan the owned documents dir and every registered root, return {key: path}.

    Files lilbee owns under ``documents_dir`` (crawl and upload output) are keyed
    by their path relative to it. Each root ``add`` registered is indexed where it
    lives: a directory root contributes its files keyed under the root's label; a
    single-file root contributes one entry keyed by the label alone. A root whose
    path has since vanished contributes nothing this pass, and its already-indexed
    sources are left in place (a dead path-link, not a removal).

    A *shard* keeps only the keys that slice owns, so one worker of a multi-GPU
    ingest holds the paths of its own slice and not the whole corpus.

    A caller that also reconciles the index passes the *rules* it will reconcile
    with, so the walk and that pass read one set of compiled patterns.
    """
    return discover_corpus(shard, rules).files


def corpus_has_at_least(count: int) -> bool:
    """Whether the corpus holds at least *count* ingestable files.

    Stops at the threshold. The answer gates the multi-GPU ingest fan-out, and
    walking a million-file tree to learn "yes, more than a few thousand" would
    cost minutes before any work starts.
    """
    entries = _walk_corpus(active_config().data_root)
    ingestable = (entry for entry in entries if entry.excluded is None)
    return any(seen >= count for seen, _ in enumerate(ingestable, start=1))
