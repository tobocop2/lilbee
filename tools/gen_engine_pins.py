#!/usr/bin/env python3
"""Write the files that copy an engine pin (``make engine-pins``); needs no network."""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
_GENERATED = "src/lilbee/_generated/engine_pins.py"
_PACK_PINS_FILE = "engine-pins.json"
_BUILD_PIN = "packaging/engine-wheel/lilbee_engine_llama_cpp/pins.py"
_INSTALL_DOC = "docs/engines/install.md"
_NOTICES = "tools/wheel-build/tool-notices"
_NOTICE_PINS = f"{_NOTICES}/pins.env"
# The list of the licence texts, one path for each line.
_NOTICE_LIST = "files.txt"
_DOC_ARCHIVE = re.compile(r"llama-swap_\d+_linux_amd64\.tar\.gz")
_DOC_FLM_TERMS = re.compile(r"(?<=/FastFlowLM/blob/)[^/]+(?=/TERMS\.md)")
_DOC_OVMS = re.compile(r"\[\S+ release\]\(\S+/model_server/releases/tag/[^)]+\)")
_LLAMA_RELEASE = re.compile(r"b\d+")
Pins = Mapping[str, str]


@dataclass(frozen=True)
class ToolRelease:
    """One tool that is downloaded from its upstream release, and its file for each computer."""

    name: str
    constant: str
    version_key: str
    repo_key: str
    stem: str
    suffixes: dict[str, str]

    def repository(self, pins: dict[str, str]) -> str:
        """The address of the upstream repository."""
        return pins[self.repo_key].removesuffix(".git")

    def key(self, cell: str) -> str:
        """The prefix of the pin keys of the download of *cell*."""
        return f"{self.name}_{cell}".upper().replace("-", "_")

    def file(self, version: str, cell: str) -> str:
        """The name of the release file of *cell* in the release *version*."""
        return self.stem.format(version=version.removeprefix("v")) + self.suffixes[cell]


LLAMA_SWAP = ToolRelease(
    name="llama-swap",
    constant="ROUTER",
    version_key="ENGINE_LLAMA_SWAP_VERSION",
    repo_key="ENGINE_LLAMA_SWAP_REPO",
    stem="llama-swap_{version}_",
    suffixes={
        "linux-x86_64": "linux_amd64.tar.gz",
        "linux-arm64": "linux_arm64.tar.gz",
        "macos-arm64": "darwin_arm64.tar.gz",
        "macos-x86_64": "darwin_amd64.tar.gz",
        "windows-x86_64": "windows_amd64.zip",
    },
)
GGUF_PARSER = ToolRelease(
    name="gguf-parser",
    constant="GGUF_PARSER",
    version_key="ENGINE_GGUF_PARSER_REF",
    repo_key="ENGINE_GGUF_PARSER_REPO",
    stem="gguf-parser-",
    suffixes={
        "linux-x86_64": "linux-amd64",
        "linux-arm64": "linux-arm64",
        "macos-arm64": "darwin-arm64",
        "macos-x86_64": "darwin-amd64",
        "windows-x86_64": "windows-amd64.exe",
    },
)
TOOL_RELEASES = (LLAMA_SWAP, GGUF_PARSER)


def _llama_version(pins: Pins) -> str:
    release = pins["LLAMA_PACK_TAG"]
    if not _LLAMA_RELEASE.fullmatch(release):
        raise SystemExit(f"LLAMA_PACK_TAG {release!r} is not a llama.cpp release tag")
    return f"1.{release.removeprefix('b')}.1"


def _tag_version(key: str) -> Callable[[Pins], str]:
    return lambda pins: pins[key].removeprefix("v")


_PACK_VERSIONS: dict[str, Callable[[Pins], str]] = {
    "llama": _llama_version,
    "mistralrs": _tag_version("MISTRALRS_TAG"),
    "tei": _tag_version("TEI_TAG"),
    "ik": lambda pins: f"0+git{pins['IK_LLAMA_COMMIT'][:12]}",
    "mlx": lambda pins: pins["MLX_LM_VERSION"],
    "ovms": lambda pins: pins["OVMS_VERSION"],
    "lemonade": lambda pins: pins["LEMONADE_VERSION"],
}


def _llama_source(pins: Pins) -> dict[str, str]:
    repo = pins["ENGINE_LLAMA_CPP_REPO"].removeprefix("https://github.com/").removesuffix(".git")
    return {"UPSTREAM_REPO": repo, "UPSTREAM_TAG": pins["ENGINE_LLAMA_CPP_REF"]}


def _mistralrs_source(pins: Pins) -> dict[str, str]:
    return {"MISTRALRS_REPO": pins["MISTRALRS_REPO"], "MISTRALRS_TAG": pins["MISTRALRS_TAG"]}


def _tei_source(pins: Pins) -> dict[str, str]:
    return {
        "TEI_REPO": f"https://github.com/{pins['TEI_REPO']}.git",
        "TEI_TAG": pins["TEI_TAG"],
        "WHEEL_VERSION": pack_version("tei", pins),
    }


def _ik_source(pins: Pins) -> dict[str, str]:
    return {"UPSTREAM_REPO": pins["IK_LLAMA_REPO"], "UPSTREAM_COMMIT": pins["IK_LLAMA_COMMIT"]}


# The source variables that a recipe reads; an engine that is not here reads its version only.
_PACK_SOURCES: dict[str, Callable[[Pins], dict[str, str]]] = {
    "llama": _llama_source,
    "mistralrs": _mistralrs_source,
    "tei": _tei_source,
    "ik": _ik_source,
}


def _require(engine: str, values: dict[str, str]) -> dict[str, str]:
    if empty := [key for key, value in values.items() if not value]:
        raise SystemExit(f"the {engine} pack has no value for {', '.join(empty)}")
    return values


def pack_version(engine: str, pins: Pins) -> str:
    """The version in the archive name of the pack of *engine*; an empty one fails."""
    return _require(engine, {"PACK_VERSION": _PACK_VERSIONS[engine](pins)})["PACK_VERSION"]


def pack_pins(engine: str, pins: Pins) -> dict[str, str]:
    """The recipe variables of the pack of *engine*; an empty value fails."""
    source = _PACK_SOURCES[engine](pins) if engine in _PACK_SOURCES else {}
    return _require(engine, {**source, "PACK_VERSION": pack_version(engine, pins)})


def render_pack_pins(pins: Pins) -> str:
    """The text of the file that holds the pins of every engine pack."""
    packs = {engine: pack_pins(engine, pins) for engine in _PACK_VERSIONS}
    return json.dumps(packs, indent=2) + "\n"


def pin_files(root: Path) -> list[Path]:
    """The files that hold the engine pins."""
    return [root / "engine-versions.env", *sorted((root / "engines").glob("*.env"))]


def read_pin_file(path: Path) -> dict[str, str]:
    """The ``KEY=value`` lines of one pin file."""
    values: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        key, separator, value = line.partition("=")
        if separator and not key.startswith("#"):
            values[key] = value
    return values


def read_pins(root: Path) -> dict[str, str]:
    """Every ``KEY=value`` of the pin files; a key belongs to one file."""
    values: dict[str, str] = {}
    for path in pin_files(root):
        for key, value in read_pin_file(path).items():
            if key in values:
                raise SystemExit(f"{key} is in two pin files")
            values[key] = value
    return values


def render(pins: dict[str, str]) -> str:
    """The generated module, laid out as ``ruff format`` leaves it."""
    names = {
        "IK_LLAMA_COMMIT": pins["IK_LLAMA_COMMIT"],
        "IK_LLAMA_PACK_VERSION": pack_version("ik", pins),
        "LEMONADE_FLM_TAG": pins["LEMONADE_FLM_TAG"],
        "LEMONADE_VERSION": pack_version("lemonade", pins),
        "LLAMA_PACK_TAG": pins["LLAMA_PACK_TAG"],
        "LLAMA_PACK_VERSION": pack_version("llama", pins),
        "MISTRALRS_VERSION": pack_version("mistralrs", pins),
        "MLX_LM_VERSION": pack_version("mlx", pins),
        "OVMS_VERSION": pack_version("ovms", pins),
        **{f"{tool.constant}_VERSION": pins[tool.version_key] for tool in TOOL_RELEASES},
        **{f"{tool.constant}_REPO": tool.repository(pins) for tool in TOOL_RELEASES},
        "TEI_VERSION": pack_version("tei", pins),
    }
    lines = [
        '"""The engine versions that lilbee runs.',
        "",
        "Generated by ``tools/gen_engine_pins.py``; do not edit by hand. Regenerate with",
        "``make engine-pins`` after an engine pin moves.",
        '"""',
        "",
        "from __future__ import annotations",
        "",
        *(f'{name} = "{value}"' for name, value in sorted(names.items())),
    ]
    for tool in TOOL_RELEASES:
        lines += _file_table(tool, pins)
    return "\n".join([*lines, ""])


def _file_table(tool: ToolRelease, pins: dict[str, str]) -> list[str]:
    """The lines of the generated table of the downloads of *tool*."""
    lines = [
        "",
        f"# The file name, sha256 and size of each {tool.name} download, by computer.",
        f"{tool.constant}_FILES: dict[str, tuple[str, str, int]] = {{",
    ]
    for cell in tool.suffixes:
        key = tool.key(cell)
        lines += [
            f'    "{cell}": (',
            f'        "{tool.file(pins[tool.version_key], cell)}",',
            f'        "{pins[key + "_SHA256"]}",',
            f"        {pins[key + '_SIZE']},",
            "    ),",
        ]
    return [*lines, "}"]


def build_pin(pins: dict[str, str]) -> str:
    """The committed identity of the bundled engine; the wheel build adds its backend."""
    pin = (
        f"llama-cpp-{pins['ENGINE_LLAMA_CPP_REF']}+swap-{pins['ENGINE_LLAMA_SWAP_VERSION']}"
        f"+gguf-{pins['ENGINE_GGUF_PARSER_REF']}"
    )
    title = '"""Engine build identity; written by tools/wheel-build/write_engine_pin.sh."""'
    return f'{title}\n\nENGINE_PIN = "{pin}"\n'


def install_doc(text: str, pins: dict[str, str]) -> str:
    """The install guide, with its router archive, OVMS release and FLM terms at the pins."""
    release = f"https://github.com/{pins['OVMS_REPO']}/releases/tag/{pins['OVMS_TAG']}"
    text = _DOC_ARCHIVE.sub(
        LLAMA_SWAP.file(pins["ENGINE_LLAMA_SWAP_VERSION"], "linux-x86_64"), text
    )
    text = _DOC_FLM_TERMS.sub(pins["LEMONADE_FLM_TAG"], text)
    return _DOC_OVMS.sub(f"[{pins['OVMS_VERSION']} release]({release})", text)


def outputs(root: Path) -> dict[Path, str]:
    """The text of each file that copies a pin, as the pin files give it."""
    pins = read_pins(root)
    doc = root / _INSTALL_DOC
    return {
        root / _GENERATED: render(pins),
        root / _PACK_PINS_FILE: render_pack_pins(pins),
        root / _BUILD_PIN: build_pin(pins),
        doc: install_doc(doc.read_text(encoding="utf-8"), pins),
    }


def notices_fault(root: Path) -> str | None:
    """Why the committed licence texts of the tools do not belong to the pins, or None."""
    pins = read_pins(root)
    wanted = [f"{tool.version_key}={pins[tool.version_key]}" for tool in TOOL_RELEASES]
    path = root / _NOTICE_PINS
    held = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
    if held == wanted:
        return _missing_notices(root / _NOTICES)
    return (
        f"the licence texts of the engine tools belong to {', '.join(held) or 'no version'}, "
        f"the pins are {', '.join(wanted)}; run: tools/wheel-build/collect_tool_notices.sh"
    )


def _missing_notices(folder: Path) -> str | None:
    """Why the licence texts are not the listed ones, or None."""
    listing = folder / _NOTICE_LIST
    listed = set(listing.read_text(encoding="utf-8").splitlines()) if listing.exists() else set()
    held = {p.relative_to(folder).as_posix() for p in folder.glob("files/**/*") if p.is_file()}
    held |= {"licences.txt"} if (folder / "licences.txt").is_file() else set()
    if listed and held == listed:
        return None
    differ = sorted(listed ^ held) or [_NOTICE_LIST]
    return (
        f"the licence texts of the engine tools differ from {_NOTICE_LIST} at {len(differ)} "
        f"paths, first {differ[0]}; run: tools/wheel-build/collect_tool_notices.sh"
    )


def main(argv: list[str] | None = None) -> int:
    """Write each stale copy, or with ``--check`` name it and exit 1.

    ``--check`` also fails when the licence texts of the tools belong to other versions.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="fail on a stale file, write nothing")
    args = parser.parse_args(argv)
    stale = False
    for path, text in outputs(_ROOT).items():
        if path.exists() and path.read_text(encoding="utf-8") == text:
            continue
        stale = True
        if args.check:
            name = path.relative_to(_ROOT).as_posix()
            print(f"{name} is out of date; run: make engine-pins", file=sys.stderr)
        else:
            path.write_text(text, encoding="utf-8", newline="\n")
    if args.check and (fault := notices_fault(_ROOT)) is not None:
        stale = True
        print(fault, file=sys.stderr)
    return 1 if stale and args.check else 0


if __name__ == "__main__":
    raise SystemExit(main())
