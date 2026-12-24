"""The plain archive of an engine pack."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import stat
import sys
import tarfile
import zipfile
from pathlib import Path

import pytest

_SCRIPT = Path(__file__).resolve().parents[1] / "tools/wheel-build/pack_archive.py"
_SPEC = importlib.util.spec_from_file_location("pack_archive", _SCRIPT)
assert _SPEC is not None and _SPEC.loader is not None
archive = importlib.util.module_from_spec(_SPEC)
sys.modules["pack_archive"] = archive
_SPEC.loader.exec_module(archive)

_LINUX = "manylinux_2_34_x86_64"
_WINDOWS = "win_amd64"
_POSIX_MODES = pytest.mark.skipif(
    sys.platform == "win32", reason="Windows files have no execute bit"
)


@pytest.fixture
def root(tmp_path: Path) -> Path:
    folder = tmp_path / "pack"
    (folder / "bin").mkdir(parents=True)
    (folder / "licenses").mkdir()
    server = folder / "bin" / "llama-server"
    server.write_bytes(b"server")
    server.chmod(0o755)
    library = folder / "bin" / "libggml.so"
    library.write_bytes(b"library")
    library.chmod(0o644)
    (folder / "licenses" / "LICENSE").write_text("MIT", encoding="utf-8")
    return folder


def _write(
    root: Path, out: Path, tag: str = _LINUX, version: str = "1.0", backend: str = "cpu"
) -> Path:
    arguments = ["write", str(root), str(out), "--engine", "llama.cpp", "--version", version]
    arguments += ["--build", "4", "--platform-tag", tag, "--backend", backend, "--license", "MIT"]
    assert archive.main(arguments) == 0
    return max(out.iterdir(), key=lambda path: path.stat().st_mtime_ns)


@pytest.mark.parametrize(
    ("tag", "name", "min_os"),
    [
        pytest.param(_LINUX, "llama.cpp-1.0-4-linux-x86_64-cpu.tar.gz", "2.34", id="linux"),
        pytest.param(
            "macosx_14_0_arm64", "llama.cpp-1.0-4-macos-arm64-cpu.tar.gz", "14.0", id="macos"
        ),
        pytest.param(_WINDOWS, "llama.cpp-1.0-4-windows-x86_64-cpu.zip", None, id="windows"),
    ],
)
def test_the_file_name_and_pack_json_state_the_cell(
    root: Path, tmp_path: Path, tag: str, name: str, min_os: str | None
) -> None:
    target = _write(root, tmp_path / "out", tag)
    assert target.name == name
    archive.unpack(target, tmp_path / "installed")
    document = json.loads((tmp_path / "installed" / "pack.json").read_text(encoding="utf-8"))
    platform = name.removeprefix("llama.cpp-1.0-4-").split("-cpu.")[0]
    assert document == {
        "schema": 1,
        "engine": "llama.cpp",
        "version": "1.0",
        "build": 4,
        "platform": platform,
        "min_os": min_os,
        "backend": "cpu",
        "license": "MIT",
    }


@_POSIX_MODES
@pytest.mark.parametrize("tag", [_LINUX, _WINDOWS], ids=["tar.gz", "zip"])
def test_a_program_keeps_its_execute_bit_through_a_round_trip(
    root: Path, tmp_path: Path, tag: str
) -> None:
    installed = tmp_path / "installed"
    archive.unpack(_write(root, tmp_path / "out", tag), installed)
    assert (installed / "bin" / "llama-server").stat().st_mode & stat.S_IXUSR
    assert not (installed / "bin" / "libggml.so").stat().st_mode & stat.S_IXUSR
    assert (installed / "bin" / "libggml.so").read_bytes() == b"library"


@pytest.mark.parametrize("tag", [_LINUX, _WINDOWS], ids=["tar.gz", "zip"])
def test_a_version_with_a_plus_stays_in_the_file_name(root: Path, tmp_path: Path, tag: str) -> None:
    target = _write(root, tmp_path / "out", tag, version="0+gitacb18b1da8df")
    assert target.name.startswith("llama.cpp-0+gitacb18b1da8df-4-")
    assert target.is_file()


def test_a_backend_takes_the_dash_spelling(root: Path, tmp_path: Path) -> None:
    target = _write(root, tmp_path / "out", backend="cuda_sm89")
    assert target.name.endswith("-cuda-sm89.tar.gz")


@_POSIX_MODES
@pytest.mark.parametrize("tag", [_LINUX, _WINDOWS], ids=["tar.gz", "zip"])
def test_one_input_gives_one_archive_of_regular_files(
    root: Path, tmp_path: Path, tag: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SOURCE_DATE_EPOCH", "1700000000")
    (root / "bin" / "libggml.so.0").symlink_to("libggml.so")
    first = _write(root, tmp_path / "first", tag)
    (root / "licenses" / "LICENSE").touch()
    second = _write(root, tmp_path / "second", tag)
    assert (
        hashlib.sha256(first.read_bytes()).digest() == hashlib.sha256(second.read_bytes()).digest()
    )
    names = [
        "pack.json",
        "bin/libggml.so",
        "bin/libggml.so.0",
        "bin/llama-server",
        "licenses/LICENSE",
    ]
    if tag == _WINDOWS:
        with zipfile.ZipFile(first) as packed:
            assert packed.namelist() == names
            assert all(stat.S_ISREG(i.external_attr >> 16) for i in packed.infolist())
    else:
        with tarfile.open(first) as tar:
            assert tar.getnames() == names
            assert all(member.isreg() for member in tar.getmembers())


@_POSIX_MODES
def test_a_link_to_a_folder_is_refused(
    root: Path, tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    (root / "lib").symlink_to("bin")
    arguments = ["write", str(root), str(tmp_path / "out"), "--engine", "tei", "--version", "1"]
    arguments += ["--build", "1", "--platform-tag", _LINUX, "--backend", "cpu", "--license", "MIT"]
    assert archive.main(arguments) == 1
    assert "link to a folder" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("change", "said"),
    [
        pytest.param({"--engine": "llama-swap"}, "not an engine", id="engine"),
        pytest.param({"--build": "0"}, "not 1 or more", id="build"),
        pytest.param({"--license": ""}, "no licence", id="licence"),
        pytest.param({"--platform-tag": "linux_x86_64"}, "not a platform tag", id="platform"),
    ],
)
def test_a_value_that_makes_no_pack_is_refused(
    root: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture,
    change: dict[str, str],
    said: str,
) -> None:
    values = {
        "--engine": "llama.cpp",
        "--version": "1",
        "--build": "1",
        "--platform-tag": _LINUX,
        "--backend": "cpu",
        "--license": "MIT",
    } | change
    arguments = ["write", str(root), str(tmp_path / "out")]
    assert archive.main(arguments + [part for pair in values.items() for part in pair]) == 1
    assert said in capsys.readouterr().err
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("missing", ["bin", "licenses", None], ids=["bin", "licenses", "pack.json"])
def test_a_folder_that_is_not_a_pack_is_refused(
    root: Path, tmp_path: Path, capsys: pytest.CaptureFixture, missing: str | None
) -> None:
    if missing is None:
        (root / "pack.json").write_text("{}", encoding="utf-8")
    else:
        (root / missing).rename(tmp_path / "elsewhere")
    arguments = ["write", str(root), str(tmp_path / "out"), "--engine", "tei", "--version", "1"]
    arguments += ["--build", "1", "--platform-tag", _LINUX, "--backend", "cpu", "--license", "MIT"]
    assert archive.main(arguments) == 1
    assert (missing or "pack.json") in capsys.readouterr().err


def test_the_unpack_command_restores_the_files(root: Path, tmp_path: Path) -> None:
    target = _write(root, tmp_path / "out")
    assert archive.main(["unpack", str(target), str(tmp_path / "installed")]) == 0
    assert (tmp_path / "installed" / "bin" / "llama-server").read_bytes() == b"server"


def _verify(target: Path, **changed: str) -> int:
    cell = {
        "engine": "llama.cpp",
        "version": "1.0",
        "build": "4",
        "platform-tag": _LINUX,
        "backend": "cpu",
        "license": "MIT",
        **changed,
    }
    options = [word for key, value in cell.items() for word in (f"--{key}", value)]
    return archive.main(["verify", str(target), *options])


@pytest.mark.parametrize("tag", [_LINUX, _WINDOWS])
def test_the_verify_command_accepts_the_archive_of_the_cell(
    root: Path, tmp_path: Path, tag: str
) -> None:
    target = _write(root, tmp_path / "out", tag)
    assert _verify(target, **{"platform-tag": tag}) == 0


@pytest.mark.parametrize(
    ("changed", "problem"),
    [
        pytest.param({"build": "5"}, "wrong name", id="build"),
        pytest.param({"license": "Apache-2.0"}, "license 'MIT', expected 'Apache-2.0'", id="lic"),
    ],
)
def test_the_verify_command_refuses_another_cell(
    root: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    changed: dict[str, str],
    problem: str,
) -> None:
    target = _write(root, tmp_path / "out")
    assert _verify(target, **changed) == 1
    assert problem in capsys.readouterr().err


@_POSIX_MODES
@pytest.mark.parametrize("tag", [_LINUX, _WINDOWS], ids=["tar.gz", "zip"])
def test_the_listing_states_the_mode_and_size_of_each_member(
    root: Path, tmp_path: Path, tag: str
) -> None:
    members = archive.listing(_write(root, tmp_path / "out", tag))
    assert members["bin/llama-server"] == archive.Member(0o755, len(b"server"), True)
    assert members["bin/libggml.so"] == archive.Member(0o644, len(b"library"), True)
