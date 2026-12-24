"""The manifest of one engine pack release, and the releases of the packs repository."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

REPOSITORY = "tobocop2/lilbee-engine-packs"
MANIFEST = "engine-manifest.json"
SCHEMA = 2
PACK_FILE = "pack.json"
ARCHIVE_SUFFIXES = (".tar.gz", ".zip")
_JQ = ".[] | {tag_name, draft, published_at, assets: [.assets[] | {name, digest, size}]}"


class PackFields(BaseModel):
    """What a manifest row and ``pack.json`` both state about one archive."""

    model_config = ConfigDict(extra="forbid", strict=True)

    engine: Literal["llama.cpp", "ik_llama.cpp", "mistral.rs", "tei", "mlx", "ovms", "lemonade"]
    version: str = Field(min_length=1)
    build: int = Field(ge=1)
    platform: Literal["linux-x86_64", "windows-x86_64", "macos-arm64"]
    min_os: str | None
    backend: str = Field(pattern="^[a-z0-9-]+$")
    license: str = Field(min_length=1)


class PackDocument(PackFields):
    """The ``pack.json`` of one archive."""

    schema_: Literal[1] = Field(alias="schema")


class PackFile(PackFields):
    """One engine archive of a release."""

    url: str
    sha256: str = Field(pattern="^[0-9a-f]{64}$")
    size: int = Field(gt=0)


class Manifest(BaseModel):
    """The ``engine-manifest.json`` asset of one release."""

    model_config = ConfigDict(extra="forbid", strict=True)

    schema_: Literal[2] = Field(alias="schema")
    files: list[PackFile]


def gh(*args: str) -> str:
    """The standard output of ``gh`` with *args*; raises ``CalledProcessError`` on a failure."""
    return subprocess.run(["gh", *args], capture_output=True, text=True, check=True).stdout


def head_commit(root: Path) -> str:
    """The commit that the checkout *root* holds."""
    done = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, check=True
    )
    return done.stdout.strip()


def releases() -> list[dict[str, Any]]:
    """Every release of the packs repository, drafts included."""
    out = gh("api", "--paginate", f"repos/{REPOSITORY}/releases", "--jq", _JQ)
    return [json.loads(line) for line in out.splitlines() if line]


def archive_assets(release: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """The engine archive assets of *release* by file name."""
    return {a["name"]: a for a in release["assets"] if a["name"].endswith(ARCHIVE_SUFFIXES)}


def digest(asset: dict[str, Any]) -> str:
    """The hex sha256 the release API states for *asset*; empty when it states none."""
    return str(asset["digest"] or "").removeprefix("sha256:")
