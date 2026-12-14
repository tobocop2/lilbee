from __future__ import annotations

import zipfile
from pathlib import Path

import pytest

from lilbee.providers.fleet.wheel_server import repeated_entries, server_problems

_SERVER = "pkg/bin/llama-server"


def _add(archive: zipfile.ZipFile, name: str, mode: int) -> None:
    info = zipfile.ZipInfo(name)
    info.external_attr = mode << 16
    archive.writestr(info, b"x")


def test_repeated_entries_counts_each_repeated_name_in_name_order() -> None:
    names = ["z", "a", "b", "z", "a", "a", "z", "z"]
    assert list(repeated_entries(names).items()) == [("a", 3), ("z", 4)]


def test_repeated_entries_is_empty_for_distinct_names() -> None:
    assert repeated_entries(["a", "b", "c"]) == {}


@pytest.mark.parametrize("modes", [(0o755, 0o644), (0o644, 0o755)])
def test_a_repeated_server_without_the_execute_bit_on_one_copy_is_a_problem(
    tmp_path: Path, modes: tuple[int, int]
) -> None:
    path = tmp_path / "w.whl"
    with zipfile.ZipFile(path, "w") as archive:
        _add(archive, _SERVER, modes[0])
        with pytest.warns(UserWarning, match="Duplicate name"):
            _add(archive, _SERVER, modes[1])
    with zipfile.ZipFile(path) as archive:
        assert server_problems(archive, "llama-server") == [
            f"holds {_SERVER!r} without the execute bit"
        ]


def test_an_exe_server_without_the_execute_bit_has_no_problem(tmp_path: Path) -> None:
    path = tmp_path / "w.whl"
    with zipfile.ZipFile(path, "w") as archive:
        _add(archive, f"{_SERVER}.exe", 0o644)
    with zipfile.ZipFile(path) as archive:
        assert server_problems(archive, "llama-server") == []


def test_a_repeated_server_with_the_execute_bit_on_every_copy_has_no_problem(
    tmp_path: Path,
) -> None:
    path = tmp_path / "w.whl"
    with zipfile.ZipFile(path, "w") as archive:
        _add(archive, _SERVER, 0o755)
        with pytest.warns(UserWarning, match="Duplicate name"):
            _add(archive, _SERVER, 0o755)
    with zipfile.ZipFile(path) as archive:
        assert server_problems(archive, "llama-server") == []
