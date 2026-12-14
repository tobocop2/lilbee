"""The source list of the executable names the version and checksum that uv.lock holds."""

from __future__ import annotations

import re
import tomllib
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
_LIST = _ROOT / "packaging/lilbee-executable/SOURCE-MPL-2.0"
_ARCHIVE = re.compile(r"(?P<name>.+)-(?P<version>\d[^-]*)\.tar\.gz")


def _normal(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def drift(lock: dict, lines: list[str]) -> list[str]:
    """One message for each line of the list that the lock contradicts."""
    locked = {_normal(pkg["name"]): pkg for pkg in lock["package"]}
    found = []
    for line in lines:
        url, checksum = line.split()
        parsed = _ARCHIVE.fullmatch(url.rsplit("/", 1)[-1])
        assert parsed is not None, f"not a source archive: {url}"
        name, version = _normal(parsed["name"]), parsed["version"]
        pkg = locked.get(name)
        if pkg is None:
            found.append(f"{name}-{version}: uv.lock does not lock {name}; delete the line")
        elif pkg["version"] != version:
            found.append(
                f"{name}: SOURCE-MPL-2.0 pins {version}, uv.lock locks {pkg['version']};"
                " update the line"
            )
        elif pkg.get("sdist", {}).get("hash") != f"sha256:{checksum}":
            found.append(f"{name}-{version}: the checksum differs from the sdist in uv.lock")
    return found


def _lines() -> list[str]:
    return _LIST.read_text(encoding="utf-8").splitlines()


def test_each_source_line_matches_the_locked_version_and_checksum() -> None:
    lock = tomllib.loads((_ROOT / "uv.lock").read_text(encoding="utf-8"))
    lines = _lines()
    assert len(lines) >= 4
    assert drift(lock, lines) == []


_LOCK = {
    "package": [
        {"name": "Tqdm", "version": "4.68.4", "sdist": {"hash": "sha256:aa"}},
        {"name": "hypothesis", "version": "6.162.0", "sdist": {"hash": "sha256:bb"}},
        {"name": "wheelonly", "version": "1.0"},
    ]
}
_URL = "https://files.pythonhosted.org/packages/source/{0}/{1}/{1}-{2}.tar.gz"


def test_a_lock_bump_is_named_as_drift() -> None:
    lines = [
        f"{_URL.format('t', 'tqdm', '4.68.4')} aa",
        f"{_URL.format('h', 'hypothesis', '6.161.6')} bb",
    ]
    assert drift(_LOCK, lines) == [
        "hypothesis: SOURCE-MPL-2.0 pins 6.161.6, uv.lock locks 6.162.0; update the line"
    ]


def test_a_changed_checksum_a_missing_package_and_a_missing_sdist_are_drift() -> None:
    lines = [
        f"{_URL.format('t', 'tqdm', '4.68.4')} cc",
        f"{_URL.format('g', 'gone', '1.0')} dd",
        f"{_URL.format('w', 'wheelonly', '1.0')} ee",
    ]
    assert drift(_LOCK, lines) == [
        "tqdm-4.68.4: the checksum differs from the sdist in uv.lock",
        "gone-1.0: uv.lock does not lock gone; delete the line",
        "wheelonly-1.0: the checksum differs from the sdist in uv.lock",
    ]
