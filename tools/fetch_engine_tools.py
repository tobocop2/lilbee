#!/usr/bin/env python3
"""Put the pinned llama-swap and gguf-parser release files into a folder, for an engine build.

Usage: fetch_engine_tools.py [--cell <cell>] <folder>

Without --cell, the files are those of the computer that runs the script, or of the
architecture that TARGET_ARCH names.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import os
import platform
import subprocess
import tarfile
import tempfile
import zipfile
from pathlib import Path

from gen_engine_pins import LLAMA_SWAP, TOOL_RELEASES, ToolRelease, read_pins

_ROOT = Path(__file__).resolve().parents[1]
_SYSTEMS = {"Linux": "linux", "Darwin": "macos", "Windows": "windows"}
_ARCHES = {
    "x86_64": "x86_64",
    "AMD64": "x86_64",
    "amd64": "x86_64",
    "aarch64": "arm64",
    "arm64": "arm64",
}
_CURL = ("curl", "--fail", "--silent", "--show-error", "--location", "--retry", "5")


def host_cell(system: str, machine: str) -> str:
    """The cell of the pin tables that fits *system* and *machine*."""
    cell = f"{_SYSTEMS.get(system, system)}-{_ARCHES.get(machine, machine)}"
    if cell not in LLAMA_SWAP.suffixes:
        raise SystemExit(f"llama-swap and gguf-parser have no pinned download for {cell}")
    return cell


def release_url(tool: ToolRelease, pins: dict[str, str], cell: str) -> str:
    """The address of the release file of *tool* for *cell*."""
    version = pins[tool.version_key]
    return f"{tool.repository(pins)}/releases/download/{version}/{tool.file(version, cell)}"


def download(url: str) -> bytes:
    """The bytes of the file at *url*; curl retries a failed transfer."""
    with tempfile.TemporaryDirectory() as folder:
        target = Path(folder) / "download"
        subprocess.run([*_CURL, "--output", str(target), url], check=True)  # noqa: S603 - pinned URL
        return target.read_bytes()


def program(filename: str, data: bytes, binary: str) -> bytes:
    """The program in the release file *filename*: the member of an archive, or the file."""
    if filename.endswith(".tar.gz"):
        with tarfile.open(fileobj=io.BytesIO(data)) as archive:
            member = archive.extractfile(binary)
            if member is None:
                raise SystemExit(f"{filename} holds no file {binary}")
            return member.read()
    if filename.endswith(".zip"):
        with zipfile.ZipFile(io.BytesIO(data)) as bundle:
            return bundle.read(binary)
    return data


def fetch(tool: ToolRelease, pins: dict[str, str], cell: str, folder: Path) -> Path:
    """Write the program of *tool* into *folder*; the download must have the pinned sha256."""
    filename = tool.file(pins[tool.version_key], cell)
    data = download(release_url(tool, pins, cell))
    expected = pins[f"{tool.key(cell)}_SHA256"]
    actual = hashlib.sha256(data).hexdigest()
    if actual != expected:
        raise SystemExit(f"{filename} has sha256 {actual}, the pin is {expected}")
    binary = f"{tool.name}.exe" if cell.startswith("windows") else tool.name
    target = folder / binary
    target.write_bytes(program(filename, data, binary))
    target.chmod(0o755)
    print(f"{target}: {filename} {expected}")
    return target


def main(argv: list[str] | None = None) -> int:
    """Fetch each tool into the folder that the arguments name."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--cell", choices=list(LLAMA_SWAP.suffixes))
    args = parser.parse_args(argv)
    folder = args.folder
    machine = os.environ.get("TARGET_ARCH") or platform.machine()
    cell = args.cell or host_cell(platform.system(), machine)
    pins = read_pins(_ROOT)
    folder.mkdir(parents=True, exist_ok=True)
    for tool in TOOL_RELEASES:
        fetch(tool, pins, cell, folder)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
