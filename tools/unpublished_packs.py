#!/usr/bin/env python3
"""Name each engine whose pinned version has no wheel in a release of the packs repository."""

from __future__ import annotations

import os
from collections.abc import Callable, Mapping
from pathlib import Path

import httpx

from gen_engine_pins import read_pins

_ROOT = Path(__file__).resolve().parents[1]
_PACKS_REPO = "tobocop2/lilbee-engine-packs"
_TIMEOUT_S = 60.0
Pins = Mapping[str, str]

# Each engine pack: the distribution of its wheel and the version that the pins give it.
PACKS: dict[str, tuple[str, Callable[[Pins], str]]] = {
    "llama.cpp": ("llama_cpp", lambda p: f"1.{p['LLAMA_PACK_TAG'].removeprefix('b')}.1"),
    "ik_llama.cpp": ("ik_llama_cpp", lambda p: f"0+git{p['IK_LLAMA_COMMIT'][:12]}"),
    "mistral.rs": ("mistral_rs", lambda p: p["MISTRALRS_TAG"].removeprefix("v")),
    "TEI": ("tei", lambda p: p["TEI_TAG"].removeprefix("v")),
    "mlx-lm": ("mlx", lambda p: p["MLX_LM_VERSION"]),
    "OpenVINO Model Server": ("ovms", lambda p: p["OVMS_VERSION"]),
    "Lemonade": ("lemonade", lambda p: p["LEMONADE_VERSION"]),
}


def published_wheels() -> set[str]:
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
    names = published_wheels()
    for engine, (distribution, version_of) in PACKS.items():
        version = version_of(pins)
        prefix = f"lilbee_engine_{distribution}-{version}-"
        if not any(name.startswith(prefix) for name in names):
            print(f"{engine}: {version}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
