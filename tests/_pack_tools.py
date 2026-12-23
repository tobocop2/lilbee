"""The pack manifest tools, and a packs repository that answers ``gh`` from memory."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from types import ModuleType
from typing import Any

from lilbee.providers.fleet.engine_record import PACKAGES_URL, wheel_cell

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests" / "fixtures" / "engine_pack_releases"
UNSHIPPED = "engine-packs-20261215-llama-rocm"
"""The fixture release whose build the committed list of the fixtures does not hold."""
PINS: dict[str, Any] = {
    "LLAMA_PACK_TAG": "b12032",
    "IK_LLAMA_COMMIT": "acb18b1da8df7cbaf76203da4d7a28c0574883e7",
    "MISTRALRS_TAG": "v0.9.5",
    "TEI_TAG": "v1.9.4",
    "MLX_LM_VERSION": "0.32.2",
    "OVMS_VERSION": "2026.4.1",
    "LEMONADE_VERSION": "2026.44.1",
}


def _load(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, ROOT / "tools" / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


_load("gen_engine_pins")
pack = _load("pack_manifest")
_load("unpublished_packs")
writer = _load("write_pack_manifest")
apply_tool = _load("apply_pack_manifests")


def read_json(name: str) -> Any:
    return json.loads((FIXTURES / name).read_text(encoding="utf-8"))


def releases_by_tag() -> dict[str, dict[str, Any]]:
    return {r["tag_name"]: r for r in read_json("releases.json")}


def manifest_of(release: dict[str, Any], licences: dict[str, str]) -> dict[str, Any]:
    """The manifest that describes every wheel of *release*."""
    files = []
    for name, asset in sorted(pack.wheel_assets(release).items()):
        version, backend, platform = pack.wheel_parts(name)
        files.append(
            {
                "engine": wheel_cell(name, name).engine,
                "version": version,
                "platform": platform,
                "backend": backend,
                "file": name,
                "url": f"{PACKAGES_URL}{release['tag_name']}/{name}",
                "sha256": pack.digest(asset),
                "size": asset["size"],
                "license": licences[name],
            }
        )
    return {"schema": 1, "files": files}


def wheel_file(folder: Path, name: str, licence: str) -> None:
    """A wheel of *name* that holds only its METADATA."""
    distribution, version = name.split("-")[:2]
    with zipfile.ZipFile(folder / name, "w") as archive:
        archive.writestr(
            f"{distribution}-{version}.dist-info/METADATA",
            f"Metadata-Version: 2.4\nLicense-Expression: {licence}\n\nbody\n",
        )
        archive.writestr("lilbee_engine/vendor/x.dist-info/METADATA", "License-Expression: MIT\n")


@dataclass
class PacksRepository:
    """The releases and manifests that ``gh`` answers with."""

    releases: list[dict[str, Any]] = field(default_factory=list)
    manifests: dict[str, str] = field(default_factory=dict)
    broken: bool = False

    def publish(self, release: dict[str, Any], manifest: dict[str, Any] | None) -> None:
        """Add a copy of *release*, with a manifest asset when *manifest* is given."""
        release = json.loads(json.dumps(release))
        if manifest is not None:
            release["assets"].append({"name": pack.MANIFEST, "digest": None, "size": 1})
            self.manifests[release["tag_name"]] = json.dumps(manifest)
        self.releases.append(release)

    def run(self, command: list[str], **_: Any) -> subprocess.CompletedProcess[str]:
        if self.broken:
            raise subprocess.CalledProcessError(1, command, stderr="HTTP 503")
        if command[1] == "api":
            out = "".join(f"{json.dumps(r)}\n" for r in self.releases)
            return subprocess.CompletedProcess(command, 0, stdout=out)
        assert command[1:3] == ["release", "download"]
        target = Path(command[command.index("--output") + 1])
        target.write_text(self.manifests[command[3]], encoding="utf-8")
        return subprocess.CompletedProcess(command, 0, stdout="")
