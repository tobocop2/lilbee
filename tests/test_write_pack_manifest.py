"""The manifest of one engine pack release."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
import zipfile
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from lilbee.providers.fleet.engine_record import PACKAGES_URL
from tests._archives import Member, write_archive

_TOOLS = Path(__file__).resolve().parents[1] / "tools"
TAG = "engine-packs-20261223-test"
_LINUX = "ik_llama.cpp-0+gitacb18b1da8df-4-linux-x86_64-cpu.tar.gz"
_WINDOWS = "llama.cpp-1.13614.0-5-windows-x86_64-cpu.zip"


def _load(name: str, path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


pack = _load("pack_manifest", _TOOLS / "pack_manifest.py")
writer = _load("write_pack_manifest", _TOOLS / "write_pack_manifest.py")
archive = _load("pack_archive", _TOOLS / "wheel-build/pack_archive.py")


def _build(folder: Path, engine: str, version: str, build: int, tag: str) -> None:
    root = folder.parent / f"root-{engine}"
    for name in ("bin/server", "licenses/LICENSE"):
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text("x", encoding="utf-8")
    stated = archive.host_of(tag)
    archive.write(root, folder, archive.Pack(engine, version, build, *stated, "cpu", "MIT"))


@pytest.fixture
def releases() -> dict[str, Any]:
    """The draft release that ``gh`` lists."""
    assets = [
        {"name": name, "digest": f"sha256:{letter * 64}", "size": size}
        for name, letter, size in ((_WINDOWS, "b", 20), (_LINUX, "a", 10))
    ]
    assets.append({"name": "notes.txt", "digest": None, "size": 1})
    return {"tag_name": TAG, "draft": True, "published_at": None, "assets": assets}


@pytest.fixture
def draft(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, releases: dict[str, Any]) -> Path:
    """A folder with the archives of the draft release."""

    def run(command: list[str], **_: Any) -> subprocess.CompletedProcess[str]:
        assert command[1] == "api"
        return subprocess.CompletedProcess(command, 0, stdout=f"{json.dumps(releases)}\n")

    monkeypatch.setattr(pack.subprocess, "run", run)
    folder = tmp_path / "archives"
    _build(folder, "ik_llama.cpp", "0+gitacb18b1da8df", 4, "manylinux_2_34_x86_64")
    _build(folder, "llama.cpp", "1.13614.0", 5, "win_amd64")
    return folder


def test_the_manifest_of_a_draft_release_reads_each_pack_json(
    draft: Path, capsys: pytest.CaptureFixture
) -> None:
    assert writer.main([TAG, str(draft)]) == 0
    manifest = json.loads(capsys.readouterr().out)
    assert manifest == {
        "schema": 2,
        "files": [
            {
                "engine": "ik_llama.cpp",
                "version": "0+gitacb18b1da8df",
                "build": 4,
                "platform": "linux-x86_64",
                "min_os": "2.34",
                "backend": "cpu",
                "license": "MIT",
                "url": f"{PACKAGES_URL}{TAG}/{_LINUX}",
                "sha256": "a" * 64,
                "size": 10,
            },
            {
                "engine": "llama.cpp",
                "version": "1.13614.0",
                "build": 5,
                "platform": "windows-x86_64",
                "min_os": None,
                "backend": "cpu",
                "license": "MIT",
                "url": f"{PACKAGES_URL}{TAG}/{_WINDOWS}",
                "sha256": "b" * 64,
                "size": 20,
            },
        ],
    }
    assert pack.Manifest.model_validate(manifest).files[0].build == 4


def test_a_release_archive_with_no_local_file_fails(
    draft: Path, capsys: pytest.CaptureFixture
) -> None:
    (draft / _LINUX).rename(draft.parent / "elsewhere.tar.gz")
    assert writer.main([TAG, str(draft)]) == 1
    captured = capsys.readouterr()
    assert _LINUX in captured.err
    assert captured.out == ""


def test_an_unknown_release_fails(draft: Path, capsys: pytest.CaptureFixture) -> None:
    assert writer.main(["engine-packs-none", str(draft)]) == 1
    assert "engine-packs-none" in capsys.readouterr().err


def test_a_release_with_no_archive_fails(
    draft: Path, capsys: pytest.CaptureFixture, releases: dict[str, Any]
) -> None:
    releases["assets"] = []
    assert writer.main([TAG, str(draft)]) == 1
    assert "no engine archive" in capsys.readouterr().err


@pytest.mark.parametrize("name", [_LINUX, _WINDOWS], ids=["tar.gz", "zip"])
@pytest.mark.parametrize("content", ["not an archive", "no pack.json"])
def test_an_archive_without_a_usable_pack_json_fails(
    draft: Path, capsys: pytest.CaptureFixture, name: str, content: str
) -> None:
    path = draft / name
    if content == "not an archive":
        path.write_text(content, encoding="utf-8")
    elif path.suffix == ".zip":
        with zipfile.ZipFile(path, "w") as packed:
            packed.writestr("bin/server", "x")
    else:
        path.write_bytes(b"\x1f\x8b\x08\x00" + b"\x00" * 20)
    assert writer.main([TAG, str(draft)]) == 1
    captured = capsys.readouterr()
    assert name in captured.err
    assert captured.out == ""


def test_a_release_asset_without_a_digest_fails(
    draft: Path, capsys: pytest.CaptureFixture, releases: dict[str, Any]
) -> None:
    for asset in releases["assets"]:
        asset["digest"] = None
    assert writer.main([TAG, str(draft)]) == 1
    captured = capsys.readouterr()
    assert "sha256" in captured.err
    assert captured.out == ""


_DOCUMENT = {
    "schema": 1,
    "engine": "llama.cpp",
    "version": "1",
    "build": 1,
    "platform": "linux-x86_64",
    "min_os": "2.34",
    "backend": "cpu",
    "license": "MIT",
}


def _stating(path: Path, document: dict[str, Any]) -> Path:
    write_archive(path, [Member("pack.json", json.dumps(document))])
    return path


def test_a_good_pack_json_is_accepted(tmp_path: Path) -> None:
    assert writer.pack_document(_stating(tmp_path / "fx.zip", _DOCUMENT)).build == 1


@pytest.mark.parametrize(
    "change",
    [
        {"schema": 2},
        {"build": 0},
        {"build": "1"},
        {"backend": "CPU"},
        {"platform": "win_amd64"},
        {"version": ""},
        {"license": ""},
        {"extra": "x"},
    ],
    ids=["schema", "build-zero", "build-text", "backend", "platform", "version", "licence", "key"],
)
def test_a_pack_json_with_a_bad_field_is_refused(tmp_path: Path, change: dict[str, Any]) -> None:
    path = _stating(tmp_path / "fx.zip", {**_DOCUMENT, **change})
    with pytest.raises(writer.WriteError, match=r"no usable pack\.json"):
        writer.pack_document(path)


def test_a_manifest_that_states_schema_1_is_refused() -> None:
    assert pack.Manifest.model_validate({"schema": 2, "files": []}).files == []
    with pytest.raises(ValueError, match="schema"):
        pack.Manifest.model_validate({"schema": 1, "files": []})
