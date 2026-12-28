"""The helper that reads engines/cells.yml and compares its cells with the shipped record."""

from __future__ import annotations

from pathlib import Path

import pytest

from lilbee._generated.engine_pins import LLAMA_PACK_VERSION
from tests import _pack_cells
from tests._pack_cells import (
    cells_below_the_record,
    pack_cells,
    pack_pins,
    published_builds,
    record_after_publish,
)


def test_published_builds_reads_the_numbers_of_the_rows_that_name_the_wheel() -> None:
    dist, version = "lilbee_engine_llama_cpp", LLAMA_PACK_VERSION
    builds = published_builds(dist, version, "cpu", "manylinux_2_34_x86_64")
    assert builds
    assert all(isinstance(number, int) for number in builds)
    assert published_builds(dist, version, "cpu", "no_such_platform") == []
    assert published_builds(dist, "0", "cpu", "manylinux_2_34_x86_64") == []


_LINUX = "manylinux_2_34_x86_64"


def _row(backend: str, build: int) -> dict[str, object]:
    return {
        "engine": "x",
        "version": "1",
        "platform": "linux-x86_64",
        "min_os": "2.34",
        "backend": backend,
        "build": build,
    }


_ROWS = [_row("cpu", 2), _row("cpu", 3), _row("cuda", 9)]


def test_a_cell_below_the_highest_row_of_its_wheel_name_is_below_the_record() -> None:
    cells = [("old", "cpu", _LINUX, 2), ("equal", "cpu", _LINUX, 3), ("next", "cpu", _LINUX, 4)]
    assert cells_below_the_record("lilbee_engine_x", "1", cells, _ROWS) == ["old"]


def test_a_cell_is_compared_with_the_rows_of_its_own_backend_only() -> None:
    cells = [("cpu", "cpu", _LINUX, 3), ("cuda", "cuda", _LINUX, 3)]
    assert cells_below_the_record("lilbee_engine_x", "1", cells, _ROWS) == ["cuda"]


def test_a_cell_with_no_row_is_refused_for_proving_nothing() -> None:
    with pytest.raises(AssertionError, match="orphan"):
        cells_below_the_record("lilbee_engine_x", "1", [("orphan", "cpu", "win_amd64", 1)], _ROWS)


def test_the_record_after_a_publish_holds_one_row_for_each_cell_at_its_number() -> None:
    cells = [("a", "cpu", _LINUX, 4)]
    after = record_after_publish("lilbee_engine_x", "1", cells, _ROWS)
    assert published_builds("lilbee_engine_x", "1", "cpu", _LINUX, after) == [4]
    assert after[0] == _ROWS[2]
    assert published_builds("lilbee_engine_x", "1", "cpu", _LINUX, _ROWS) == [2, 3]


_CELLS_FILE = (
    "engines:\n  llama:\n    pins: {TAG: b1}\n"
    "    cells:\n      - {cell: a, build_number: 3}\n      - {cell: b}\n"
)


@pytest.fixture
def cells_file(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    path = tmp_path / "cells.yml"
    path.write_text(_CELLS_FILE, encoding="utf-8")
    monkeypatch.setattr(_pack_cells, "CELLS_FILE", path)
    return path


def test_pack_pins_returns_the_pins_of_the_engine(cells_file: Path) -> None:
    assert pack_pins("llama") == {"TAG": "b1"}


def test_pack_cells_returns_the_cells_of_the_engine_in_file_order(cells_file: Path) -> None:
    assert pack_cells("llama") == [{"cell": "a", "build_number": 3}, {"cell": "b"}]


def test_pack_cells_fails_for_an_engine_the_file_lacks(cells_file: Path) -> None:
    with pytest.raises(KeyError, match="nope"):
        pack_cells("nope")


def test_the_helper_reads_the_cells_file_of_this_repository() -> None:
    assert [cell["cell"] for cell in pack_cells("ik")] == ["linux-x86_64-cpu", "linux-x86_64-cuda"]
