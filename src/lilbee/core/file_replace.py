"""Rename a file into place, riding out the Windows sharing refusal a reader causes."""

from __future__ import annotations

import errno
import os
import shutil
import sys
import time
from pathlib import Path

# A short, bounded retry rides out a reader that holds the file; a longer refusal still raises.
_REPLACE_ATTEMPTS = 5
_REPLACE_RETRY_DELAY_S = 0.05


def replace_past_sharing_refusal(
    source: Path | str, target: Path | str, retry_delay_s: float = _REPLACE_RETRY_DELAY_S
) -> None:
    """Replace *target* with *source*; on Windows, retry a refused replace a bounded few times.

    *retry_delay_s* is the wait between two attempts.
    """
    if sys.platform == "win32":
        for _ in range(_REPLACE_ATTEMPTS - 1):
            try:
                os.replace(source, target)
                return
            except PermissionError:
                time.sleep(retry_delay_s)
    os.replace(source, target)


def move_past_sharing_refusal(source: Path | str, target: Path | str) -> None:
    """Move *source* to *target*; a move across devices copies, any other refusal is retried."""
    try:
        replace_past_sharing_refusal(source, target)
    except OSError as exc:
        if exc.errno != errno.EXDEV:
            raise
        shutil.move(source, target)
