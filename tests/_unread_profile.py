"""A profile file that the system does not let lilbee read."""

from __future__ import annotations

import errno
from pathlib import Path
from typing import Any

import pytest

UNREAD_FOR_CLIENT = "Cannot read the file: Permission denied. Check the server logs for details."


def refuse_to_open(monkeypatch: pytest.MonkeyPatch, path: Path) -> None:
    """Make each read of *path* fail as a file without read permission does."""
    opened = Path.open

    def refuse(self: Path, *args: Any, **kwargs: Any) -> Any:
        if self == path:
            raise PermissionError(errno.EACCES, "Permission denied", str(self))
        return opened(self, *args, **kwargs)

    monkeypatch.setattr(Path, "open", refuse)
