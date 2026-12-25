"""The build workflow of the engine-packs repository, for the tests that read it."""

from __future__ import annotations

import json
import os
from importlib import resources
from pathlib import Path
from typing import Any, cast

import pytest
import yaml

WORKFLOW_ENV = "ENGINE_PACKS_WORKFLOW"
CELLS_ENV = "ENGINE_PACKS_CELLS"
Cell = tuple[str, str, str, int]  # name, backend, platform, build number


def shipped_rows() -> list[dict[str, Any]]:
    """The rows of the shipped record of engine packs."""
    record = resources.files("lilbee.providers.fleet").joinpath("engine_packs.json")
    return cast(list[dict[str, Any]], json.loads(record.read_text(encoding="utf-8")))


_ENGINES = {
    "lilbee_engine_llama_cpp": "llama.cpp",
    "lilbee_engine_ik_llama_cpp": "ik_llama.cpp",
    "lilbee_engine_mistral_rs": "mistral.rs",
}


def _engine(dist: str) -> str:
    """The engine id of a manifest row, for the distribution name a pack recipe builds."""
    return _ENGINES.get(dist, dist.removeprefix("lilbee_engine_"))


def _tag_fields(tag: str) -> tuple[str, str | None]:
    """The platform and floor of a manifest row, for the platform tag a pack recipe builds."""
    if tag == "win_amd64":
        return "windows-x86_64", None
    system, major, minor, _ = tag.split("_", 3)
    platform = "macos-arm64" if system == "macosx" else "linux-x86_64"
    return platform, f"{major}.{minor}"


def _cell_fields(dist: str, version: str, backend: str, tag: str) -> dict[str, Any]:
    platform, min_os = _tag_fields(tag)
    return {
        "engine": _engine(dist),
        "version": version,
        "platform": platform,
        "min_os": min_os,
        "backend": backend.replace("_", "-"),
    }


def _names_cell(row: dict[str, Any], cell: dict[str, Any]) -> bool:
    return all(row[field] == value for field, value in cell.items())


def published_builds(
    dist: str,
    version: str,
    backend: str,
    platform: str,
    rows: list[dict[str, Any]] | None = None,
) -> list[int]:
    """The build numbers that the rows (the shipped record if None) hold for this cell."""
    try:
        cell = _cell_fields(dist, version, backend, platform)
    except ValueError:
        return []
    return [
        int(row["build"])
        for row in (shipped_rows() if rows is None else rows)
        if _names_cell(row, cell)
    ]


def cells_below_the_record(
    dist: str, version: str, cells: list[Cell], rows: list[dict[str, Any]] | None = None
) -> list[str]:
    """The names of the cells that build a number under a row of the same cell.

    A cell that equals its row is allowed: the publish step refuses an existing file name, so one
    name never holds two wheels, and the rows are rewritten to the cell numbers after a publish.
    """
    below = []
    for name, backend, platform, build in cells:
        published = published_builds(dist, version, backend, platform, rows)
        assert published, name
        if build < max(published):
            below.append(name)
    return below


def record_after_publish(
    dist: str, version: str, cells: list[Cell], rows: list[dict[str, Any]] | None = None
) -> list[dict[str, Any]]:
    """A copy of the rows in which the pack of each cell replaces the row of that cell."""
    after = list(shipped_rows() if rows is None else rows)
    for _name, backend, platform, build in cells:
        cell = _cell_fields(dist, version, backend, platform)
        after = [row for row in after if not _names_cell(row, cell)]
        after.append({**cell, "build": build})
    return after


def pack_workflow() -> Path:
    """The path in ENGINE_PACKS_WORKFLOW; fail when CI is set and it is empty, else skip."""
    path = os.environ.get(WORKFLOW_ENV)
    if path:
        return Path(path)
    message = f"{WORKFLOW_ENV} names the build workflow of the engine-packs repository"
    if os.environ.get("CI"):
        pytest.fail(message, pytrace=False)
    pytest.skip(message)


def _pack_engine(engine: str) -> dict[str, Any]:
    """The entry of one engine in ENGINE_PACKS_CELLS; fail in CI if unset, else skip."""
    path = os.environ.get(CELLS_ENV)
    if not path:
        message = f"{CELLS_ENV} names the cells file of the engine-packs repository"
        if os.environ.get("CI"):
            pytest.fail(message, pytrace=False)
        pytest.skip(message)
    engines = yaml.safe_load(Path(path).read_text(encoding="utf-8"))["engines"]
    return cast(dict[str, Any], engines[engine])


def pack_cells(engine: str) -> list[dict[str, Any]]:
    """The cells of one engine in ENGINE_PACKS_CELLS; fail in CI if unset, else skip."""
    return cast(list[dict[str, Any]], _pack_engine(engine)["cells"])


def pack_pins(engine: str) -> dict[str, str]:
    """The pins of one engine in ENGINE_PACKS_CELLS, if any; fail in CI if unset, else skip."""
    return cast(dict[str, str], _pack_engine(engine).get("pins", {}))
