#!/usr/bin/env python3
"""Move the engine pins of one group to their newest upstream releases.

An engine moves whole or not at all: a release without a file that its pack needs is held, and the
output names it. A failed request stops the run before the first write.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import tempfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any

import httpx

from gen_engine_pins import (
    GGUF_PARSER,
    LLAMA_SWAP,
    ToolRelease,
    pin_files,
    read_pins,
)

_ROOT = Path(__file__).resolve().parents[1]
_API = "https://api.github.com"
_RAW = "https://raw.githubusercontent.com"
_SEMVER = r"v(\d+)\.(\d+)\.(\d+)"
_PYPI_VERSION = r"(\d+)\.(\d+)\.(\d+)"
_DIGEST_PREFIX = "sha256:"
# transformers declares kernels, a torch GPU library, and only kernels needs tomlkit.
_MLX_UNSHIPPED = ("kernels", "tomlkit")
_TIMEOUT_S = 300.0
Pins = Mapping[str, str]


class Group(StrEnum):
    """The engines that move in one pull request."""

    BUNDLED = "bundled"
    PACKS = "packs"


class HeldError(Exception):
    """The newest release cannot be taken; the text says why."""


@dataclass(frozen=True)
class Proposal:
    """New pin values, the files made again with them, and why a newer release is left out."""

    values: dict[str, str] = field(default_factory=dict)
    files: dict[str, str] = field(default_factory=dict)
    held: str = ""


Rule = Callable[[Pins], Proposal]


def _get(url: str) -> httpx.Response:
    headers = {"User-Agent": "lilbee"}
    if url.startswith(_API) and os.environ.get("GH_TOKEN"):
        headers["Authorization"] = f"Bearer {os.environ['GH_TOKEN']}"
    response = httpx.get(url, headers=headers, follow_redirects=True, timeout=_TIMEOUT_S)
    response.raise_for_status()
    return response


def _version(shape: str, tag: str) -> tuple[int, ...]:
    """The number of *tag*, or ``()`` when it does not have the *shape* of a release."""
    match = re.fullmatch(shape, tag)
    return tuple(int(part) for part in match.groups()) if match else ()


def _dotted(version: tuple[int, ...]) -> str:
    return ".".join(str(part) for part in version)


def _newest(
    repo: str, shape: str, current: str, *, prereleases: bool = False
) -> dict[str, Any] | None:
    """The release with the highest number above *current*, or ``None``."""
    floor = _version(shape, current)
    releases = [
        release
        for release in _get(f"{_API}/repos/{repo}/releases?per_page=100").json()
        if _version(shape, release["tag_name"]) > floor
        and not release["draft"]
        and (prereleases or not release["prerelease"])
    ]
    return max(releases, key=lambda r: _version(shape, r["tag_name"]), default=None)


def _asset(release: dict[str, Any], name: str) -> tuple[str, str]:
    """The sha256 and size of a release file: GitHub's digest, else the hash of its bytes."""
    for asset in release["assets"]:
        if asset["name"] == name:
            digest = asset.get("digest") or ""
            if not digest.startswith(_DIGEST_PREFIX):
                content = _get(asset["browser_download_url"]).content
                digest = _DIGEST_PREFIX + hashlib.sha256(content).hexdigest()
            return digest.removeprefix(_DIGEST_PREFIX), str(asset["size"])
    raise HeldError(f"{release['tag_name']} has no {name}")


def _tag_rule(repo_key: str, tag_key: str, shape: str, *, prereleases: bool = False) -> Rule:
    """The rule of an engine whose whole pin is one release tag."""

    def propose(pins: Pins) -> Proposal:
        repo = pins[repo_key].removeprefix("https://github.com/").removesuffix(".git")
        release = _newest(repo, shape, pins[tag_key], prereleases=prereleases)
        return Proposal({tag_key: release["tag_name"]} if release else {})

    return propose


def _download_pins(tool: ToolRelease, release: dict[str, Any]) -> dict[str, str]:
    """The version and the sha256 and size of each download of *tool* in *release*."""
    tag = release["tag_name"]
    values = {tool.version_key: tag}
    for cell in tool.suffixes:
        sha256, size = _asset(release, tool.file(tag, cell))
        values |= {f"{tool.key(cell)}_SHA256": sha256, f"{tool.key(cell)}_SIZE": size}
    return values


def _tool_rule(tool: ToolRelease, shape: str) -> Rule:
    """The rule of a tool that is downloaded from its release."""

    def propose(pins: Pins) -> Proposal:
        repo = tool.repository(dict(pins)).removeprefix("https://github.com/")
        release = _newest(repo, shape, pins[tool.version_key])
        return Proposal(_download_pins(tool, release) if release else {})

    return propose


def _ik(pins: Pins) -> Proposal:
    head = str(_get(f"{_API}/repos/{pins['IK_LLAMA_REPO']}/commits/main").json()["sha"])
    return Proposal({} if head == pins["IK_LLAMA_COMMIT"] else {"IK_LLAMA_COMMIT": head})


def _archives(prefix: str, release: dict[str, Any], linux: str, windows: str) -> dict[str, str]:
    tag = release["tag_name"]
    return {
        f"{prefix}_VERSION": tag.removeprefix("v"),
        f"{prefix}_TAG": tag,
        f"{prefix}_ARCHIVE": linux,
        f"{prefix}_ARCHIVE_SHA256": _asset(release, linux)[0],
        f"{prefix}_WINDOWS_ARCHIVE": windows,
        f"{prefix}_WINDOWS_ARCHIVE_SHA256": _asset(release, windows)[0],
    }


def _ovms(pins: Pins) -> Proposal:
    repo = pins["OVMS_REPO"]
    release = _newest(repo, _SEMVER, pins["OVMS_TAG"])
    if release is None:
        return Proposal()
    tag = release["tag_name"]
    stem = tag.removeprefix("v") + "_python_off"
    values = _archives("OVMS", release, f"ovms_ubuntu22_{stem}.tar.gz", f"ovms_windows_{stem}.zip")
    versions = _get(f"{_RAW}/{repo}/{tag}/versions.mk").text
    commit = re.search(r"^OV_GENAI_BRANCH \?= ([0-9a-f]{40})$", versions, re.MULTILINE)
    if commit is None:
        raise HeldError(f"versions.mk of {tag} names no OpenVINO GenAI commit")
    return Proposal({**values, "OVMS_GENAI_COMMIT": commit.group(1)})


def _lemonade(pins: Pins) -> Proposal:
    repo = pins["LEMONADE_REPO"]
    release = _newest(repo, _SEMVER, pins["LEMONADE_TAG"])
    if release is None:
        return Proposal()
    tag = release["tag_name"]
    stem = "lemonade-embeddable-" + tag.removeprefix("v")
    values = _archives("LEMONADE", release, f"{stem}-ubuntu-x64.tar.gz", f"{stem}-windows-x64.zip")
    backends = _get(f"{_RAW}/{repo}/{tag}/src/cpp/resources/backend_versions.json").json()
    return Proposal({**values, "LEMONADE_FLM_TAG": backends["flm"]["npu"]})


def _pypi(name: str) -> dict[tuple[int, ...], list[dict[str, Any]]]:
    """The files of each final version of a PyPI project, yanked files left out."""
    releases = _get(f"https://pypi.org/pypi/{name}/json").json()["releases"]
    found = {_version(_PYPI_VERSION, version): files for version, files in releases.items()}
    kept = {key: [f for f in files if not f["yanked"]] for key, files in found.items() if key}
    return {key: files for key, files in kept.items() if files}


def _wheel(files: Sequence[dict[str, Any]], ending: str) -> dict[str, Any] | None:
    return next((f for f in files if f["filename"].endswith(ending)), None)


def _openvino(pins: Pins) -> Proposal:
    newest, files = max(_pypi("openvino").items(), key=lambda pair: pair[0])
    version = _dotted(newest)
    if version == pins["OPENVINO_VERSION"]:
        return Proposal()
    wheel = _wheel(files, "-cp312-cp312-manylinux_2_28_x86_64.whl")
    if wheel is None:
        raise HeldError(f"{version} has no cp312 manylinux_2_28 wheel")
    return Proposal(
        {
            "OPENVINO_VERSION": version,
            "OPENVINO_WHEEL_URL": wheel["url"],
            "OPENVINO_WHEEL_SHA256": wheel["digests"]["sha256"],
        }
    )


def _mlx(pins: Pins) -> Proposal:
    """The newest mlx-lm with the newest mlx that has files for the macOS floor of the pack."""
    lm = _dotted(max(_pypi("mlx-lm")))
    python = "cp" + pins["MLX_PYTHON"].replace(".", "")
    ending = f"-{pins['MLX_PLATFORM']}.whl"
    cores = _pypi("mlx")
    metal = _pypi("mlx-metal")
    urls: dict[tuple[int, ...], list[str]] = {}
    for version, files in cores.items():
        core = _wheel(files, f"-{python}-{python}{ending}")
        shaders = _wheel(metal.get(version, []), ending)
        if core and shaders:
            urls[version] = [core["url"], shaders["url"]]
    if not urls:
        raise HeldError(f"no mlx release has files for {pins['MLX_PLATFORM']}")
    chosen = max(urls)
    newest = max(cores)
    held = ""
    if newest > chosen:
        held = f"mlx {_dotted(newest)} has no files for {pins['MLX_PLATFORM']}"
    values = {"MLX_LM_VERSION": lm, "MLX_VERSION": _dotted(chosen)}
    if all(pins[key] == value for key, value in values.items()):
        return Proposal(held=held)
    lock = _lock(pins, lm, urls[chosen])
    return Proposal(values, {pins["MLX_REQUIREMENTS"]: lock}, held)


def _lock(pins: Pins, lm: str, urls: list[str]) -> str:
    """The hashed requirements of the new versions; other packages keep theirs where possible."""
    current = (_ROOT / pins["MLX_REQUIREMENTS"]).read_text(encoding="utf-8")
    header = "".join(line for line in current.splitlines(keepends=True) if line.startswith("# "))
    with tempfile.TemporaryDirectory() as folder:
        source, out = Path(folder, "in.txt"), Path(folder, "out.txt")
        source.write_text(
            f"mlx-lm=={lm}\nmlx @ {urls[0]}\nmlx-metal @ {urls[1]}\n", encoding="utf-8"
        )
        out.write_text(current, encoding="utf-8")
        command = ["uv", "pip", "compile", "--python-platform", "aarch64-apple-darwin"]
        command += ["--python-version", pins["MLX_PYTHON"], "--generate-hashes", "--no-header"]
        command += [f"--no-emit-package={name}" for name in _MLX_UNSHIPPED]
        command += ["--no-annotate", "--quiet", str(source), "-o", str(out)]
        # The command is uv with pin values and PyPI file URLs, never a shell string.
        done = subprocess.run(command, capture_output=True, text=True, check=False)  # noqa: S603
        if done.returncode:
            reason = " ".join(done.stderr.split())  # the report reads one line for each held engine
            raise HeldError(f"mlx-lm {lm} does not resolve with these mlx files: {reason}")
        return header + out.read_text(encoding="utf-8")


GROUPS: dict[Group, dict[str, Rule]] = {
    Group.BUNDLED: {
        "llama-swap": _tool_rule(LLAMA_SWAP, r"v(\d+)"),
        "gguf-parser": _tool_rule(GGUF_PARSER, _SEMVER),
    },
    Group.PACKS: {
        # llama.cpp marks every b build as a prerelease.
        "llama.cpp": _tag_rule("LLAMA_PACK_REPO", "LLAMA_PACK_TAG", r"b(\d+)", prereleases=True),
        "ik_llama.cpp": _ik,
        "mistral.rs": _tag_rule("MISTRALRS_REPO", "MISTRALRS_TAG", _SEMVER),
        "TEI": _tag_rule("TEI_REPO", "TEI_TAG", _SEMVER),
        "mlx-lm": _mlx,
        "OpenVINO": _openvino,
        "OpenVINO Model Server": _ovms,
        "Lemonade": _lemonade,
    },
}


def _write(proposals: Sequence[Proposal]) -> None:
    values = {key: value for proposal in proposals for key, value in proposal.values.items()}
    for path in pin_files(_ROOT):
        lines = path.read_text(encoding="utf-8").splitlines()
        new = [
            f"{key}={values[key]}" if (key := line.partition("=")[0]) in values else line
            for line in lines
        ]
        if new != lines:
            path.write_text("\n".join(new) + "\n", encoding="utf-8", newline="\n")
    for proposal in proposals:
        for name, text in proposal.files.items():
            (_ROOT / name).write_text(text, encoding="utf-8", newline="\n")


def main(argv: list[str] | None = None) -> int:
    """Move one group, and print one line for each engine that moves or is held."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", type=Group, choices=list(Group))
    group = parser.parse_args(argv).group
    pins = read_pins(_ROOT)
    proposals: list[Proposal] = []
    for engine, propose in GROUPS[group].items():
        try:
            proposal = propose(pins)
        except HeldError as reason:
            proposal = Proposal(held=str(reason))
        proposals.append(proposal)
        if proposal.held:
            print(f"held {engine}: {proposal.held}")
        if proposal.values:
            moved = {
                k: v for k, v in proposal.values.items() if not k.endswith(("_SHA256", "_SIZE"))
            }
            print(f"bumped {engine}: {json.dumps(moved)}")
    _write(proposals)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
