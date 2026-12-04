"""Shared wiki utilities: frontmatter parsing, constants, page targets."""

from __future__ import annotations

import logging
import os
import re
import tempfile
import threading
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any

import psutil
import yaml

from lilbee.core.file_replace import replace_past_sharing_refusal

log = logging.getLogger(__name__)

MIN_CLUSTER_SOURCES = 3  # minimum unique sources for a synthesis page

# Held by every mutating wiki entry point (build, synthesize, prune, draft
# accept, lint's log append, post-ingest update) while it writes. Pages,
# index.md and log.md are shared files that CLI, TUI, MCP and HTTP all reach
# inside one process, so the serialization lives with the writers rather than
# on any one surface. Re-entrant: a writer holding it calls helpers that take
# it again (a prune that lints, a lint that records a log entry).
WIKI_BUILD_LOCK = threading.RLock()

# A temp file of ``atomic_write_text``: this prefix, the writer's process id, a
# hyphen, what ``mkstemp`` adds, and the suffix.
_TEMP_PREFIX = ".lilbee-"
_TEMP_SUFFIX = ".tmp"
_TEMP_NAME_RE = re.compile(
    rf"{re.escape(_TEMP_PREFIX)}(?P<pid>[0-9]+)-[a-z0-9_]+{re.escape(_TEMP_SUFFIX)}"
)


class WikiSubdir(StrEnum):
    """Filesystem subdirectory under ``$data_root/$wiki_dir/``."""

    SUMMARIES = "summaries"
    SYNTHESIS = "synthesis"
    CONCEPTS = "concepts"
    ENTITIES = "entities"
    DRAFTS = "drafts"
    ARCHIVE = "archive"


class WikiPageType(StrEnum):
    """Kind of wiki page. Values are used as frontmatter/API labels."""

    SUMMARY = "summary"
    SYNTHESIS = "synthesis"
    CONCEPT = "concept"
    ENTITY = "entity"
    DRAFT = "draft"
    ARCHIVE = "archive"


WIKI_CONTENT_SUBDIRS: tuple[WikiSubdir, ...] = (
    WikiSubdir.SUMMARIES,
    WikiSubdir.SYNTHESIS,
    WikiSubdir.CONCEPTS,
    WikiSubdir.ENTITIES,
)


def count_pages_in(wiki_root: Path, subdirs: Sequence[WikiSubdir]) -> int:
    """Count ``.md`` pages under *subdirs* of *wiki_root*, at any depth."""
    total = 0
    for subdir in subdirs:
        directory = wiki_root / subdir
        if directory.is_dir():
            total += sum(1 for _ in directory.rglob("*.md"))
    return total


def total_wiki_pages(wiki_root: Path) -> int:
    """Count published ``.md`` pages across every wiki content subdir.

    ``wiki build`` writes concepts/entities/synthesis pages, while summaries come
    from draft-accept, so counting only summaries (+ drafts) reports zero pages
    after a normal build even though searchable pages exist.
    """
    return count_pages_in(wiki_root, WIKI_CONTENT_SUBDIRS)


WIKI_DISABLED_ERROR = "wiki not enabled"

# Generic, path-free error for a draft slug that fails traversal validation.
# Shared across every transport (REST/CLI/MCP/TUI) so the absolute candidate
# path from validate_path_within is never echoed to a caller.
INVALID_DRAFT_SLUG_ERROR = "invalid draft slug"

# PENDING-marker keyword phrases written into ``drafts/<slug>.md`` by the
# batched generator and matched by the drafts-review surface. Centralized
# here so the gen-side writer and the drafts-side reader agree on the
# exact wording. Changing a keyword here requires updating any cached
# markers on disk (one-shot find -delete or a regen).
PENDING_MARKER_KEYWORD_PARSE = "PENDING: batch parse failed"
PENDING_MARKER_KEYWORD_COLLISION = "PENDING: concept slug collision"

# Marker lines tolerate whitespace variation, so cached markers written by an
# older build still classify the same way for every reader.
# Opening text of each marker, used by the writers.
PENDING_PARSE_MARKER_PREFIX = f"<!-- {PENDING_MARKER_KEYWORD_PARSE}"
PENDING_COLLISION_MARKER_PREFIX = f"<!-- {PENDING_MARKER_KEYWORD_COLLISION}"

# Matched by every reader. Keyword spacing is loose because cached markers
# vary, and the match is anchored because a marker is always the first thing on
# its line: a body quoting one mid-line is content, not a placeholder. The tail
# is non-greedy rather than [^>]*, because a comment ends at "-->" and the
# writers interpolate raw source filenames, which may contain ">".
_PARSE_KEYWORD_PATTERN = PENDING_MARKER_KEYWORD_PARSE.replace(" ", r"\s+")
_COLLISION_KEYWORD_PATTERN = PENDING_MARKER_KEYWORD_COLLISION.replace(" ", r"\s+")
PENDING_PARSE_MARKER_RE = re.compile(rf"\s*<!--\s*{_PARSE_KEYWORD_PATTERN}.*?-->", re.IGNORECASE)
PENDING_COLLISION_MARKER_RE = re.compile(
    rf"\s*<!--\s*{_COLLISION_KEYWORD_PATTERN}.*?-->", re.IGNORECASE
)


def is_pending_marker_text(text: str) -> bool:
    """Whether *text* opens with a PENDING marker rather than review content.

    One definition for every reader. The markers are always written as the
    first line, and the keyword spacing is matched loosely because cached
    markers vary, so a stricter prefix test would disagree with the drafts
    surface about the same file.
    """
    first_line = text.splitlines()[0] if text else ""
    return any(
        pattern.match(first_line)
        for pattern in (PENDING_PARSE_MARKER_RE, PENDING_COLLISION_MARKER_RE)
    )


class PendingKind(StrEnum):
    """Reason a wiki draft is in ``drafts/`` instead of a published page.

    Derived from a draft's leading marker line and surfaced through
    ``DraftInfo.pending_kind`` to CLI / HTTP / MCP callers. StrEnum members
    serialise as their string value, so the JSON payload stays a plain
    string. ``DRIFT`` is display-only, never written to disk, but exposed so
    consumers don't hard-code ``"drift"``.
    """

    PARSE = "parse"
    COLLISION = "collision"
    DRIFT = "drift"


class WikiLogAction(StrEnum):
    """Verbs written into ``wiki/log.md`` audit-trail entries.

    Distinct from WIKI_STATUS_* (which are result statuses returned to
    CLI/MCP/HTTP callers); these label internal audit-trail rows.
    """

    GENERATED = "generated"
    BUILD = "build"
    SYNTHESIZE = "synthesize"
    INGEST = "ingest"
    LINT = "lint"
    PRUNE = "prune"


SUBDIR_TO_TYPE: dict[str, WikiPageType] = {
    WikiSubdir.SUMMARIES.value: WikiPageType.SUMMARY,
    WikiSubdir.SYNTHESIS.value: WikiPageType.SYNTHESIS,
    WikiSubdir.CONCEPTS.value: WikiPageType.CONCEPT,
    WikiSubdir.ENTITIES.value: WikiPageType.ENTITY,
    WikiSubdir.DRAFTS.value: WikiPageType.DRAFT,
    WikiSubdir.ARCHIVE.value: WikiPageType.ARCHIVE,
}

# One source of truth for sidebar-style headings keyed by page type.
# Consumed by ``wiki/index.py`` and the TUI sidebar via
# ``cli/tui/messages.WIKI_TYPE_HEADINGS``.
WIKI_TYPE_HEADINGS: dict[WikiPageType, str] = {
    WikiPageType.CONCEPT: "Concepts",
    WikiPageType.ENTITY: "Entities",
    WikiPageType.SUMMARY: "Source Summaries",
    WikiPageType.SYNTHESIS: "Synthesis",
}


@dataclass(frozen=True)
class PageTarget:
    """Grouping of page location fields for wiki generation."""

    wiki_root: Path
    subdir: str
    slug: str
    wiki_source: str
    page_type: str
    label: str
    # Whether this page replaces the documents it was written from. True for a
    # build, whose source is the one document the page summarizes. False when
    # the sources merely mention the subject: pruning them would delete every
    # document that named it.
    supersedes_sources: bool = True


def atomic_write_text(path: Path, text: str) -> None:
    """Write *text* to *path* via a temp file and ``os.replace``, creating parents.

    A crash mid-write leaves the previous page intact rather than a truncated
    one. ``mkstemp`` creates the temp file owner-only and ``os.replace`` keeps
    that mode. The temp file carries the writer's process id in its name.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    prefix = f"{_TEMP_PREFIX}{os.getpid()}-"
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=prefix, suffix=_TEMP_SUFFIX)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
        replace_past_sharing_refusal(tmp_name, path)
    except BaseException:
        Path(tmp_name).unlink(missing_ok=True)
        raise


def rewrite_keeping_time(path: Path, text: str) -> None:
    """Replace the text of the file *path* atomically; it keeps its access and modified times."""
    written = path.stat()
    atomic_write_text(path, text)
    os.utime(path, ns=(written.st_atime_ns, written.st_mtime_ns))


def _left_by_a_dead_writer(name: str) -> bool:
    """Whether *name* is a temp file of ``atomic_write_text`` whose process has ended."""
    match = _TEMP_NAME_RE.fullmatch(name)
    return match is not None and not psutil.pid_exists(int(match["pid"]))


def remove_dead_temp_files(wiki_root: Path) -> None:
    """Delete each temp file under *wiki_root* that a wiki writer left when its process died."""
    with WIKI_BUILD_LOCK:
        for directory, _subdirs, names in os.walk(wiki_root):
            for name in filter(_left_by_a_dead_writer, names):
                left = Path(directory, name)
                try:
                    left.unlink(missing_ok=True)
                except OSError as exc:
                    log.warning("Could not delete the leftover temp file %s: %s", left, exc)


def frontmatter_span(lines: list[str]) -> tuple[int, int] | None:
    """The line indexes of the frontmatter's opening and closing ``---``, or None without one.

    A draft carries its marker comments above the frontmatter (drift,
    collision, origin), so the leading marker run is skipped before the
    opening delimiter is looked for. The writers separate stacked markers with
    a blank line, so blank lines are consumed too once a marker has been seen,
    and never before one: a page with no marker still requires ``---`` on line
    zero. Scans line by line so ``---`` inside YAML content is not mistaken for
    the closing delimiter.
    """
    start = 0
    seen_marker = False
    while start < len(lines):
        stripped = lines[start].lstrip()
        is_marker = stripped.startswith("<!--")
        is_blank_after_marker = seen_marker and not stripped
        if not (is_marker or is_blank_after_marker):
            break
        seen_marker = seen_marker or is_marker
        start += 1
    if start >= len(lines) or lines[start].strip() != "---":
        return None
    for i in range(start + 1, len(lines)):
        if lines[i].strip() == "---":
            return start, i
    return None


def parse_frontmatter(text: str) -> dict[str, Any]:
    """Extract YAML frontmatter fields from a wiki page string; empty without frontmatter."""
    lines = text.splitlines()
    span = frontmatter_span(lines)
    if span is None:
        return {}
    start, end_idx = span
    block = "\n".join(lines[start + 1 : end_idx])
    try:
        return yaml.safe_load(block) or {}
    except yaml.YAMLError:
        return {}
