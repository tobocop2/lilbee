"""The pack record: one manifest row per published engine archive, read from package data."""

from __future__ import annotations

import json
from collections.abc import Mapping
from importlib import resources
from typing import Any, Literal

from packaging.version import Version
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from lilbee.core.client_text import ClientFacing

PACKS_RELEASES_URL = "https://github.com/tobocop2/lilbee-engine-packs/releases"
PACKAGES_URL = f"{PACKS_RELEASES_URL}/download/"
RECORD_FILE = "engine_packs.json"
_URL = r"^https://[A-Za-z0-9.-]+(:\d+)?/([A-Za-z0-9][A-Za-z0-9._-]*/)+[A-Za-z0-9._+-]+$"
_VERSION = r"^[A-Za-z0-9][A-Za-z0-9._+-]*$"

Manifests = Mapping[str, Mapping[str, Mapping[str, Mapping[str, Any]]]]
Licences = Mapping[str, Mapping[str, Mapping[str, str]]]


class PackRecordError(ClientFacing, ValueError):
    """A row of the pack record cannot be used."""


class PackRow(BaseModel):
    """One row of a pack release manifest; every key is always present."""

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    engine: Literal["llama.cpp", "ik_llama.cpp", "mistral.rs", "tei", "mlx", "ovms", "lemonade"]
    version: str = Field(pattern=_VERSION)
    build: int = Field(ge=1)
    platform: Literal["linux-x86_64", "windows-x86_64", "macos-arm64"]
    min_os: str | None = Field(pattern=r"^\d+\.\d+$")
    backend: str = Field(pattern=r"^[a-z0-9-]+$")
    url: str = Field(pattern=_URL)
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    size: int = Field(gt=0)
    license: str = Field(min_length=1)

    @model_validator(mode="after")
    def _floor_per_platform(self) -> PackRow:
        if (self.min_os is None) != self.platform.startswith("windows-"):
            rule = "empty on Windows and set on every other platform"
            raise ValueError(f"the field min_os must be {rule}")
        return self

    @property
    def key(self) -> str:
        """The cell key, ``<platform>-<backend>``."""
        return f"{self.platform}-{self.backend}"


def public_version(version: str) -> Version:
    """The public part of a pack version: the text before a ``+`` local label."""
    return Version(version.split("+")[0])


def _row(index: int, entry: Any) -> PackRow:
    try:
        return PackRow.model_validate(entry)
    except ValidationError as error:
        fault = error.errors()[0]
        where = ".".join(str(part) for part in fault["loc"]) or "the row"
        raise PackRecordError(f"row {index}: {where}: {fault['msg']}.") from error


def parse_rows(record: Any) -> list[PackRow]:
    """The rows of *record*. Refuses a bad row by number, and two rows of one cell."""
    if not isinstance(record, list):
        raise PackRecordError("the pack record is not a list of rows.")
    if not record:
        raise PackRecordError("the pack record has no rows.")
    rows = [_row(index, entry) for index, entry in enumerate(record, start=1)]
    seen: set[tuple[str, str, str]] = set()
    for index, row in enumerate(rows, start=1):
        cell = (row.engine, row.version, row.key)
        if cell in seen:
            raise PackRecordError(
                f"row {index}: {row.engine} {row.version} already has a pack for {row.key}."
            )
        seen.add(cell)
    return rows


def build_manifests(record: Any) -> Manifests:
    """The download table of the record: a row per engine, version and cell."""
    table: dict[str, dict[str, dict[str, Any]]] = {}
    for row in parse_rows(record):
        asset = row.model_dump(include={"sha256", "url", "size", "min_os"})
        table.setdefault(row.engine, {}).setdefault(row.version, {})[row.key] = asset
    return table


def build_licences(record: Any) -> Licences:
    """The licence expression of each row, by engine, version and cell."""
    table: dict[str, dict[str, dict[str, str]]] = {}
    for row in parse_rows(record):
        table.setdefault(row.engine, {}).setdefault(row.version, {})[row.key] = row.license
    return table


def read_record() -> Any:
    """The shipped record as parsed JSON."""
    text = (
        resources.files("lilbee.providers.fleet").joinpath(RECORD_FILE).read_text(encoding="utf-8")
    )
    try:
        return json.loads(text)
    except json.JSONDecodeError as error:
        raise PackRecordError(f"the pack record is not JSON: {error}.") from error
