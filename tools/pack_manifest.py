"""The manifest of one engine pack release, and the releases of the packs repository."""

from __future__ import annotations

import json
import subprocess
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from lilbee.providers.fleet.engine_record import wheel_cell

REPOSITORY = "tobocop2/lilbee-engine-packs"
MANIFEST = "engine-manifest.json"
SCHEMA = 1
_JQ = ".[] | {tag_name, draft, published_at, assets: [.assets[] | {name, digest, size}]}"


class PackFile(BaseModel):
    """One engine wheel of a release."""

    model_config = ConfigDict(extra="forbid", strict=True)

    engine: str
    version: str
    platform: str
    backend: str
    file: str
    url: str
    sha256: str = Field(pattern="^[0-9a-f]{64}$")
    size: int = Field(gt=0)
    license: str = Field(min_length=1)


class Manifest(BaseModel):
    """The ``engine-manifest.json`` asset of one release."""

    model_config = ConfigDict(extra="forbid", strict=True)

    schema_: Literal[1] = Field(alias="schema")
    files: list[PackFile]


def gh(*args: str) -> str:
    """The standard output of ``gh`` with *args*; raises ``CalledProcessError`` on a failure."""
    return subprocess.run(["gh", *args], capture_output=True, text=True, check=True).stdout


def releases() -> list[dict[str, Any]]:
    """Every release of the packs repository, drafts included."""
    out = gh("api", "--paginate", f"repos/{REPOSITORY}/releases", "--jq", _JQ)
    return [json.loads(line) for line in out.splitlines() if line]


def wheel_assets(release: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """The engine wheel assets of *release* by file name."""
    return {a["name"]: a for a in release["assets"] if a["name"].endswith(".whl")}


def digest(asset: dict[str, Any]) -> str:
    """The hex sha256 the release API states for *asset*; empty when it states none."""
    return str(asset["digest"] or "").removeprefix("sha256:")


def wheel_parts(name: str) -> tuple[str, str, str]:
    """The version, backend and platform tag of an engine wheel file name."""
    wheel_cell(name, name)  # refuses a name that is not one of an engine wheel
    _, version, build, _, _, platform = name.removesuffix(".whl").split("-")
    return version, build.split(".", 1)[1], platform
