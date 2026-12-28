#!/usr/bin/env python3
"""Name each engine whose pinned version has no pack in a release of the packs repository."""

from __future__ import annotations

import os
from pathlib import Path

import httpx

from gen_engine_pins import pack_version, read_pins

_ROOT = Path(__file__).resolve().parents[1]
_PACKS_REPO = "tobocop2/lilbee-engine-packs"
_TIMEOUT_S = 60.0

# Each engine pack: its engine id and its key in the pack pins.
PACKS: dict[str, tuple[str, str]] = {
    "llama.cpp": ("llama.cpp", "llama"),
    "ik_llama.cpp": ("ik_llama.cpp", "ik"),
    "mistral.rs": ("mistral.rs", "mistralrs"),
    "TEI": ("tei", "tei"),
    "mlx-lm": ("mlx", "mlx"),
    "OpenVINO Model Server": ("ovms", "ovms"),
    "Lemonade": ("lemonade", "lemonade"),
}


def published_assets() -> set[str]:
    """The name of every asset of every published release of the packs repository."""
    headers = {"User-Agent": "lilbee"}
    if token := os.environ.get("GH_TOKEN"):
        headers["Authorization"] = f"Bearer {token}"
    url = f"https://api.github.com/repos/{_PACKS_REPO}/releases?per_page=100"
    names: set[str] = set()
    while url:
        response = httpx.get(url, headers=headers, timeout=_TIMEOUT_S)
        response.raise_for_status()
        for release in response.json():
            if not release["draft"]:
                names.update(asset["name"] for asset in release["assets"])
        url = response.links.get("next", {}).get("url", "")
    return names


def main() -> int:
    """Print ``<engine>: <version>`` for each pinned pack that is not published."""
    pins = read_pins(_ROOT)
    names = published_assets()
    for engine, (engine_id, key) in PACKS.items():
        version = pack_version(key, pins)
        prefix = f"{engine_id}-{version}-"
        if not any(name.startswith(prefix) for name in names):
            print(f"{engine}: {version}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
