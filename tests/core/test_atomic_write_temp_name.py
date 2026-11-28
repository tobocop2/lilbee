"""An atomic write that finds its temp name taken leaves the other writer's file alone."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest

from lilbee.core.security import sibling_temp_path, write_private_text, write_text_atomically


@pytest.mark.parametrize("write", [write_private_text, write_text_atomically])
def test_a_taken_temp_name_is_refused_and_left_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, write: Callable[[Path, str], None]
) -> None:
    monkeypatch.setattr("lilbee.core.security.secrets.token_hex", lambda n: "ab" * n)
    target = tmp_path / "mine.toml"
    theirs = sibling_temp_path(target)
    theirs.write_text("another writer's file", encoding="utf-8")

    with pytest.raises(FileExistsError) as caught:
        write(target, "x = 1\n")

    assert caught.value.filename == str(target)
    assert theirs.read_text(encoding="utf-8") == "another writer's file"
    assert not target.exists()
