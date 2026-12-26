"""User locks of this test process that read as the locks of another process."""

from collections.abc import Callable
from pathlib import Path

import pytest

from lilbee.runtime import engine_lock


def as_other_process(monkeypatch: pytest.MonkeyPatch, is_other: Callable[[Path], bool]) -> None:
    """The live user lock files that *is_other* accepts read as locks of another process."""
    real = engine_lock._live_user

    def live_user(path: Path) -> engine_lock.EngineUser | None:
        user = real(path)
        return engine_lock.EngineUser.OTHER_PROCESS if user and is_other(path) else user

    monkeypatch.setattr(engine_lock, "_live_user", live_user)
