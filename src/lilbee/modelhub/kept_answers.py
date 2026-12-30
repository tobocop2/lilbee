"""Answers kept on disk, one JSON object per file."""

from __future__ import annotations

import json
import logging
import os
import tempfile
import threading
from pathlib import Path

log = logging.getLogger(__name__)


class KeptAnswers:
    """Answers by key in one file, replaced whole so no reader sees half of it."""

    def __init__(self, path: Path) -> None:
        self._path = path
        self._lock = threading.Lock()

    def get(self, key: str) -> dict[str, str] | None:
        """The answer kept for *key*; None when there is none or the file is damaged."""
        return self.all().get(key)

    def keep(self, key: str, answer: dict[str, str]) -> None:
        """Add one answer."""
        with self._lock:
            answers = {**self.all(), key: answer}
            folder = self._path.parent
            try:
                folder.mkdir(parents=True, exist_ok=True)
                handle, name = tempfile.mkstemp(suffix=".tmp", dir=folder)
                os.close(handle)
                partial = Path(name)
                try:
                    partial.write_text(json.dumps(answers), encoding="utf-8")
                    os.replace(partial, self._path)
                finally:
                    partial.unlink(missing_ok=True)
            except OSError as exc:
                log.debug("Could not keep an answer: %s", exc)

    def all(self) -> dict[str, dict[str, str]]:
        """Every kept answer by key; none when the file is missing or damaged."""
        try:
            return dict(json.loads(self._path.read_text(encoding="utf-8")))
        except (OSError, ValueError, TypeError):
            return {}
