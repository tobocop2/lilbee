"""Source ids in the frontmatter of a wiki draft, and the pass that records them in old drafts."""

from __future__ import annotations

import json
import logging
import os
from collections.abc import Callable, Mapping
from pathlib import Path

from lilbee.core.frontmatter import frontmatter_span, parse_frontmatter
from lilbee.core.security import write_private_text

log = logging.getLogger(__name__)

# Frontmatter field listing the sources a generated page was written from.
DRAFT_SOURCES_FIELD = "sources"

# Frontmatter field of a draft naming the id of each source path it was written with.
SOURCE_IDS_FIELD = "source_ids"


def with_source_ids(content: str, source_ids: Mapping[str, str]) -> str:
    """*content* with a frontmatter line naming the id of each source path it shows."""
    lines = content.split("\n")
    span = frontmatter_span(lines)
    if span is None:
        return content
    _start, end = span
    lines.insert(end, f"{SOURCE_IDS_FIELD}: {json.dumps(dict(sorted(source_ids.items())))}")
    return "\n".join(lines)


def _read_utf8(path: Path) -> str | None:
    """The text of *path*, or None when it cannot be read as UTF-8."""
    try:
        return path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return None


def _rewrite_keeping_time(path: Path, text: str) -> None:
    """Replace the text of the file *path* atomically; it keeps its access and modified times."""
    written = path.stat()
    write_private_text(path, text)
    os.utime(path, ns=(written.st_atime_ns, written.st_mtime_ns))


def key_drafts(drafts_dir: Path, keyed_ids: Callable[[list[str]], dict[str, str]]) -> None:
    """Record the source ids in each draft under *drafts_dir* that lists sources and names no ids.

    *keyed_ids* gives the id of each cited name that a source row holds. A draft that
    gets no id stays as written, and none is deleted. Each write replaces the draft whole.
    """
    for draft in sorted(drafts_dir.rglob("*.md")):
        text = _read_utf8(draft)
        if text is None:
            continue
        fields = parse_frontmatter(text)
        # Frontmatter is untyped YAML: a hand-edited draft can hold a string or a list.
        if not isinstance(fields, dict):
            continue
        listed = fields.get(DRAFT_SOURCES_FIELD)
        if not isinstance(listed, list) or SOURCE_IDS_FIELD in fields:
            continue
        source_ids = keyed_ids([str(name) for name in listed])
        # No wiki lock: a build holds it while it waits for the open that runs this.
        if not source_ids or _read_utf8(draft) != text:
            continue
        try:
            _rewrite_keeping_time(draft, with_source_ids(text, source_ids))
        except OSError as exc:
            log.warning("Cannot write the source ids of %s (%s): it stays as written", draft, exc)
