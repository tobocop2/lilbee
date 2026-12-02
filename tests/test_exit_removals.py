"""The files a forced exit deletes."""

from __future__ import annotations

from pathlib import Path

import pytest

from lilbee.runtime.exit_removals import ExitRemovals


def test_remove_all_deletes_a_held_file(tmp_path: Path) -> None:
    removals = ExitRemovals()
    held = tmp_path / "held.tmp"
    held.write_text("x", encoding="utf-8")
    other = tmp_path / "other.tmp"
    other.write_text("y", encoding="utf-8")

    with removals.hold(held):
        removals.remove_all()

    assert not held.exists()
    assert other.exists()


def test_a_file_whose_block_ended_is_left_alone(tmp_path: Path) -> None:
    removals = ExitRemovals()
    done = tmp_path / "done.txt"
    done.write_text("x", encoding="utf-8")

    with removals.hold(done):
        pass
    removals.remove_all()

    assert done.exists()


def test_a_block_that_raises_still_lets_go_of_the_file(tmp_path: Path) -> None:
    removals = ExitRemovals()
    done = tmp_path / "done.txt"
    done.write_text("x", encoding="utf-8")

    with pytest.raises(RuntimeError, match="boom"), removals.hold(done):
        raise RuntimeError("boom")
    removals.remove_all()

    assert done.exists()


def test_a_missing_file_does_not_stop_the_rest(tmp_path: Path) -> None:
    removals = ExitRemovals()
    gone = tmp_path / "gone.tmp"
    present = tmp_path / "present.tmp"
    present.write_text("x", encoding="utf-8")

    with removals.hold(gone), removals.hold(present):
        removals.remove_all()

    assert not present.exists()


def test_a_file_that_cannot_be_deleted_does_not_stop_the_rest(tmp_path: Path) -> None:
    removals = ExitRemovals()
    directory = tmp_path / "a-directory"
    directory.mkdir()  # unlink on a directory raises an OSError
    present = tmp_path / "present.tmp"
    present.write_text("x", encoding="utf-8")

    with removals.hold(directory), removals.hold(present):
        removals.remove_all()

    assert not present.exists()
    assert directory.is_dir()
