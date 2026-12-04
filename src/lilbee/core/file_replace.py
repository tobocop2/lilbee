"""Rename a file into place, riding out the sharing refusal Windows gives while a reader holds it."""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

# A short, bounded retry rides out a reader that holds the file; a longer refusal still raises.
_REPLACE_ATTEMPTS = 5
_REPLACE_RETRY_DELAY_S = 0.05


def replace_past_sharing_refusal(source: Path | str, target: Path | str) -> None:
    """Replace *target* with *source*; on Windows, retry a refused replace a bounded few times."""
    if sys.platform == "win32":
        for _ in range(_REPLACE_ATTEMPTS - 1):
            try:
                os.replace(source, target)
                return
            except PermissionError:
                time.sleep(_REPLACE_RETRY_DELAY_S)
    os.replace(source, target)
