"""A test seam for an editor that saves config.toml while the product reads it."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import pytest

from lilbee.core import settings as persistent_settings

_EDITOR_SAVE_NS = 1_700_000_007_000_000_000


def editor_saves_during_first_read(
    monkeypatch: pytest.MonkeyPatch, path: Path, data: bytes
) -> list[int]:
    """The first read of config.toml sees an editor rewrite the file; returns the rewrites."""
    rewrites: list[int] = []
    real = persistent_settings.load_toml

    def read(handle: Any) -> dict[str, Any]:
        if rewrites:
            return real(handle)
        rewrites.append(1)
        values = real(handle)
        with path.open("r+b") as writer:
            writer.truncate(0)
            writer.write(data)
        os.utime(path, ns=(_EDITOR_SAVE_NS, _EDITOR_SAVE_NS))
        return values

    monkeypatch.setattr(persistent_settings, "load_toml", read)
    return rewrites
