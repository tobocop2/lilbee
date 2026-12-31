"""The ``.lilbee`` folder of a project: its folders and its ``.gitignore``."""

from __future__ import annotations

import logging
from pathlib import Path

from lilbee.core.security import rewrite_text_atomically, write_text_atomically

log = logging.getLogger(__name__)

# The folder in the data root that holds the exports a tool call writes.
EXPORTS_DIRNAME = "exports"
_GITIGNORE_NAME = ".gitignore"
# What git leaves out: the index, and the exports, which hold the text of the documents.
_GITIGNORE_TEXT = f"data/\n{EXPORTS_DIRNAME}/\n"
# The lines of a .gitignore from 0.6.900rc2 or older that nobody changed.
_OLDER_GITIGNORE_LINES = [b"data/"]


def create_local_root(root: Path) -> None:
    """Make the folders and the ``.gitignore`` of a new library at *root*."""
    (root / "documents").mkdir(parents=True)
    (root / "data").mkdir(parents=True)
    write_text_atomically(root / _GITIGNORE_NAME, _GITIGNORE_TEXT)


def refresh_gitignore(root: Path) -> None:
    """Bring an older ``.gitignore`` in *root* up to date; one that a person changed stays."""
    path = root / _GITIGNORE_NAME
    try:
        if path.is_file() and path.read_bytes().splitlines() == _OLDER_GITIGNORE_LINES:
            rewrite_text_atomically(path, _GITIGNORE_TEXT)
    except OSError as exc:
        log.warning("Cannot update %s, so git can see the exports folder: %s", path, exc)
