"""Atomic text writes whose temp files name their writer, so a sweep can tell a dead one's."""

from __future__ import annotations

import os
import re
import tempfile
from pathlib import Path

import psutil

from lilbee.core.file_replace import replace_past_sharing_refusal

# A temp file of ``atomic_write_text``: this prefix, the writer's process id, a
# hyphen, what ``mkstemp`` adds, and the suffix.
_TEMP_PREFIX = ".lilbee-"
_TEMP_SUFFIX = ".tmp"
_TEMP_NAME_RE = re.compile(
    rf"{re.escape(_TEMP_PREFIX)}(?P<pid>[0-9]+)-[a-z0-9_]+{re.escape(_TEMP_SUFFIX)}"
)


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


def left_by_a_dead_writer(name: str) -> bool:
    """Whether *name* is a temp file of ``atomic_write_text`` whose process has ended."""
    match = _TEMP_NAME_RE.fullmatch(name)
    return match is not None and not psutil.pid_exists(int(match["pid"]))
