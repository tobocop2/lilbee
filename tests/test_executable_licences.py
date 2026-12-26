"""The licence collector of the executable build accepts every installed package that ships.

The build stops on a package whose licence the collector cannot read, and only a build of the
executable runs the collector. This runs it on the installed dependencies of lilbee.
"""

from __future__ import annotations

import pathlib
import shutil
import subprocess
import sys
import sysconfig
import tomllib
from importlib import metadata

import pytest
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

pytestmark = pytest.mark.skipif(
    sys.platform != "linux", reason="one platform reads the shared dependencies"
)

_ROOT = pathlib.Path(__file__).resolve().parents[1]
_SCRIPT = _ROOT / "tools/wheel-build/collect_python_licences.py"
_NOTICES = _ROOT / "packaging/lilbee-executable"


def _shipped() -> set[str]:
    """The names of the installed packages that lilbee and its release extra require."""
    seen: set[tuple[str, frozenset[str]]] = set()
    queue = [("lilbee", frozenset({"release"}))]
    while queue:
        name, extras = queue.pop()
        if (name, extras) in seen:
            continue
        try:
            requires = metadata.distribution(name).requires or []
        except metadata.PackageNotFoundError:
            continue
        seen.add((name, extras))
        for requirement in map(Requirement, requires):
            marker = requirement.marker
            if marker is None or any(marker.evaluate({"extra": e}) for e in {"", *extras}):
                queue.append((canonicalize_name(requirement.name), frozenset(requirement.extras)))
    return {name for name, _ in seen}


def _not_locked(installed: dict[str, str], lock: str) -> list[str]:
    """The installed packages whose version is not one that the uv.lock text *lock* holds."""
    locked: dict[str, set[str]] = {}
    for package in tomllib.loads(lock)["package"]:
        locked.setdefault(canonicalize_name(package["name"]), set()).add(package["version"])
    return [
        f"{name} {version}"
        for name, version in sorted(installed.items())
        if version not in locked.get(name, set())
    ]


def _stage(site: pathlib.Path, shipped: set[str]) -> set[str]:
    """Copy the dist-info folders of the *shipped* packages to *site*; return their stems."""
    staged = set()
    for dist in pathlib.Path(sysconfig.get_path("purelib")).glob("*.dist-info"):
        stem = dist.name.removesuffix(".dist-info")
        if canonicalize_name(stem.rsplit("-", 1)[0]) in shipped:
            shutil.copytree(dist, site / dist.name)
            staged.add(stem)
    return staged


def _supplied(staged: set[str], out: pathlib.Path) -> pathlib.Path:
    """The supplied licences of the build, for the packages that are installed here."""
    lines = []
    for line in (_NOTICES / "supplied-licences.txt").read_text(encoding="utf-8").splitlines():
        words = line.split()
        if words and words[0] in staged:
            words[1] = (_NOTICES / words[1]).as_posix()
            lines.append(" ".join(words))
    out.write_text("\n".join(lines), encoding="utf-8")
    return out


def test_a_version_that_the_lock_does_not_hold_is_named() -> None:
    lock = """
[[package]]
name = "Some_Parser"
version = "2.1"

[[package]]
name = "painter"
version = "4.0"

[[package]]
name = "painter"
version = "5.0"
"""
    installed = {"some-parser": "2.1", "painter": "5.0"}
    assert _not_locked(installed, lock) == []
    assert _not_locked({**installed, "some-parser": "2.0", "new-tool": "1.0"}, lock) == [
        "new-tool 1.0",
        "some-parser 2.0",
    ]


def test_every_installed_dependency_passes_the_licence_collector(tmp_path: pathlib.Path) -> None:
    shipped = _shipped()
    installed = {name: metadata.version(name) for name in shipped}
    other = _not_locked(installed, (_ROOT / "uv.lock").read_text(encoding="utf-8"))
    if other:
        pytest.skip(f"the executable is built from uv.lock, not from: {', '.join(other)}")
    site = tmp_path / "python" / "site-packages"
    site.mkdir(parents=True)
    (site.parent / "LICENSE.txt").write_text(
        "PYTHON SOFTWARE FOUNDATION LICENSE VERSION 2\n", encoding="utf-8"
    )
    staged = _stage(site, shipped)
    names = {canonicalize_name(stem.rsplit("-", 1)[0]) for stem in staged}
    assert {"agent-client-protocol", "lancedb"} <= names
    done = subprocess.run(
        [
            sys.executable,
            "-I",
            str(_SCRIPT),
            "--allow-gnu-text",
            str(_NOTICES / "gnu-text-allowed.txt"),
            "--without",
            str(_NOTICES / "excluded-packages.txt"),
            str(site),
            str(tmp_path / "out"),
            str(tmp_path / "terms"),
            str(_supplied(staged, tmp_path / "supplied.txt")),
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    assert done.returncode == 0, done.stderr
