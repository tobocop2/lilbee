"""The lookup of an engine's server file in its installed build."""

from __future__ import annotations

from pathlib import Path

import pytest

from lilbee.providers.fleet import host_caps
from lilbee.providers.fleet.engines import choice


class _Store:
    def __init__(self, build: Path | None) -> None:
        self._build = build

    def complete_build(self, lock: object) -> Path | None:
        return self._build


def _build(tmp_path: Path, *names: str) -> Path:
    build = tmp_path / "build"
    (build / "pkg" / "bin").mkdir(parents=True)
    for name in names:
        (build / "pkg" / "bin" / name).write_bytes(b"x")
    return build


def _find(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, build: Path | None) -> Path | None:
    monkeypatch.setattr(choice, "engines_root", lambda models_dir: tmp_path)
    monkeypatch.setattr(choice, "EngineStore", lambda root: _Store(build))
    monkeypatch.setattr(choice, "host_lock", lambda pin, host: None)
    host = host_caps.collect(system="Linux", machine="x86_64", cpu_info={}, nvidia=None)
    return choice.store_tool({}, "ovms", host)


def test_a_build_with_the_tool_gives_its_path(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    build = _build(tmp_path, "ovms", "ovms_shared.so")
    assert _find(monkeypatch, tmp_path, build) == build / "pkg" / "bin" / "ovms"


def test_a_windows_build_gives_the_exe_and_not_a_library_that_starts_with_its_name(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    build = _build(tmp_path, "ovms_shared.dll", "ovms.exe", "ovms_x.dll")
    assert _find(monkeypatch, tmp_path, build) == build / "pkg" / "bin" / "ovms.exe"


def test_a_build_with_only_a_longer_name_has_no_tool(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    build = _build(tmp_path, "ovms_shared.dll")
    assert _find(monkeypatch, tmp_path, build) is None


def test_no_complete_build_has_no_tool(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    assert _find(monkeypatch, tmp_path, None) is None
