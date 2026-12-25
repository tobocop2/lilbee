"""The Windows pack of OpenVINO Model Server: the repack of the zip archive and the pack check."""

from __future__ import annotations

import calendar
import importlib.util
import json
import os
import re
import stat
import zipfile
from pathlib import Path
from types import ModuleType

import pytest

from lilbee.providers.fleet.engines import ovms

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / "tools" / "wheel-build"
ADAPTER = Path(ovms.__file__)
PIN = (ROOT / "engines" / "ovms.env").read_text(encoding="utf-8")
VERSION = "2026.4.1"
NAME = f"ovms-{VERSION}-1-windows-x86_64-openvino.zip"
_ZIP_TIME = (2026, 11, 17, 12, 0, 0)
_ZIP_EPOCH = calendar.timegm(_ZIP_TIME)
_PLAIN = (stat.S_IFREG | 0o644) << 16
FFMPEG_LIBRARIES = (
    "avcodec-61.dll",
    "avformat-61.dll",
    "avutil-59.dll",
    "swscale-8.dll",
    "swresample-5.dll",
    "avdevice-61.dll",
    "avfilter-10.dll",
    "postproc-58.dll",
    "opencv_videoio_ffmpeg4140_64.dll",
)


def _load(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, TOOLS / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


repack = _load("repack_ovms")
check = _load("check_ovms_pack")
pack_archive = check.pack_archive


def _files() -> dict[str, bytes]:
    return {
        "ovms.exe": b"exe",
        "openvino.dll": b"ov",
        "tbb12.dll": b"tbb",
        "espeak-ng.dll": b"gpl",
        "espeak-ng-data/": b"",
        "espeak-ng-data/en_dict": b"d",
        "install_ovms_service.bat": b"bat",
        "setupvars.bat": b"bat",
        "setupvars.ps1": b"ps1",
        "LICENSE": b"Apache",
        "thirdparty-licenses/libgt2.LICENSE.txt": b"git",
        "thirdparty-licenses/ittnotify-GPL-2.0-only.txt": b"gpl2",
        "thirdparty-licenses/ippicv-EULA.rtf": b"ipp",
        "thirdparty-licenses/boringssl.LICENSE.txt": b"ssl",
        "thirdparty-licenses/espeak-ng.LICENSE.txt": b"wrong",
        "thirdparty-licenses/ngsolve.LICENSE.txt": b"ngs",
        "thirdparty-licenses/ffmpeg-license.txt": b"lgpl",
        "thirdparty-licenses/ffmpeg-readme.txt": b"readme",
        "thirdparty-licenses/zlib.LICENSE.txt": b"zlib",
    }


def _zip(path: Path, files: dict[str, bytes], prefix: str = "ovms/") -> Path:
    with zipfile.ZipFile(path, "w") as archive:
        for name, data in files.items():
            archive.writestr(zipfile.ZipInfo(f"{prefix}{name}", date_time=_ZIP_TIME), data)
    return path


def _tree(tmp_path: Path, files: dict[str, bytes] | None = None) -> tuple[Path, int]:
    archive = _zip(tmp_path / "ovms_windows.zip", files or _files())
    tree = tmp_path / "tree"
    return tree, repack.repack(archive, tree)


def _relative(tree: Path) -> set[str]:
    return {p.relative_to(tree).as_posix() for p in tree.rglob("*") if p.is_file()}


def test_repack_places_the_server_the_libraries_and_the_notices(tmp_path: Path) -> None:
    tree, _ = _tree(tmp_path)
    assert _relative(tree) == {
        "licenses/LICENSE-ovms",
        "licenses/NOTICE-libgit2",
        "licenses/NOTICE-ittnotify-GPL-2.0",
        "licenses/NOTICE-INTEL-IPP",
        "licenses/NOTICE-OpenSSL",
        "licenses/THIRD-PARTY/ovms/zlib.LICENSE.txt",
        "bin/ovms.exe",
        "bin/openvino.dll",
        "bin/tbb12.dll",
    }
    assert (tree / "licenses/NOTICE-INTEL-IPP").read_bytes() == b"ipp"
    assert (tree / "bin/openvino.dll").read_bytes() == b"ov"


def test_repack_returns_the_time_of_the_server_in_the_zip(tmp_path: Path) -> None:
    _, epoch = _tree(tmp_path)
    assert epoch == _ZIP_EPOCH


def test_the_server_is_executable_and_the_libraries_are_not(tmp_path: Path) -> None:
    tree, _ = _tree(tmp_path)
    exe = (tree / "bin/ovms.exe").stat().st_mode
    dll = (tree / "bin/openvino.dll").stat().st_mode
    assert exe & stat.S_IXUSR or os.name == "nt"
    assert not dll & stat.S_IXUSR


@pytest.mark.parametrize(
    "name",
    [
        "espeak-ng.dll",
        "espeak-ng-data/en_dict",
        "install_ovms_service.bat",
        "setupvars.bat",
        "setupvars.ps1",
        "thirdparty-licenses/espeak-ng.LICENSE.txt",
        "thirdparty-licenses/ngsolve.LICENSE.txt",
        "thirdparty-licenses/ffmpeg-license.txt",
        "thirdparty-licenses/ffmpeg-readme.txt",
    ],
)
def test_repack_leaves_out_what_the_windows_pack_does_not_run(tmp_path: Path, name: str) -> None:
    assert name in _files()
    tree, _ = _tree(tmp_path)
    assert name.rsplit("/", 1)[-1] not in {p.name for p in tree.rglob("*")}


def test_repack_leaves_out_a_dropped_file_whatever_its_case(tmp_path: Path) -> None:
    files = {k: v for k, v in _files().items() if k != "espeak-ng.dll"} | {"ESPEAK-NG.DLL": b"x"}
    tree, _ = _tree(tmp_path, files)
    assert not any("espeak" in p.lower() for p in _relative(tree))


@pytest.mark.parametrize("name", [*FFMPEG_LIBRARIES, "avcodec-62.dll", "SWSCALE-9.DLL"])
def test_repack_refuses_an_ffmpeg_library_and_names_it(tmp_path: Path, name: str) -> None:
    with pytest.raises(SystemExit, match=re.escape(f"{name} is an ffmpeg library")):
        _tree(tmp_path, _files() | {name: b"x"})


def test_repack_refuses_an_ffmpeg_library_in_a_folder(tmp_path: Path) -> None:
    with pytest.raises(SystemExit, match=r"plugins/avcodec-61\.dll is an ffmpeg library"):
        _tree(tmp_path, _files() | {"plugins/avcodec-61.dll": b"x"})


def test_repack_refuses_a_file_it_does_not_know(tmp_path: Path) -> None:
    with pytest.raises(SystemExit, match=r"python/x\.py is not a file of the server"):
        _tree(tmp_path, _files() | {"python/x.py": b"x"})


@pytest.mark.parametrize("name", ["other/ovms.exe", "/ovms/ovms.exe", "ovms/../ovms.exe"])
def test_repack_refuses_an_entry_outside_the_root_folder(tmp_path: Path, name: str) -> None:
    archive = _zip(tmp_path / "a.zip", {name: b"x"}, prefix="")
    with pytest.raises(SystemExit, match="is not under ovms/ in the archive"):
        repack.repack(archive, tmp_path / "tree")


def test_repack_refuses_an_archive_without_the_server(tmp_path: Path) -> None:
    files = {k: v for k, v in _files().items() if k != "ovms.exe"}
    with pytest.raises(SystemExit, match=r"no ovms\.exe"):
        _tree(tmp_path, files)


def test_main_prints_the_time_of_the_server_in_the_zip(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    archive = _zip(tmp_path / "ovms_windows.zip", _files())
    assert repack.main(["x", str(archive), str(tmp_path / "tree")]) == 0
    assert capsys.readouterr().out == f"SOURCE_DATE_EPOCH={_ZIP_EPOCH}\n"


def _pack(
    tmp_path: Path,
    skip: tuple[str, ...] = (),
    extra: dict[str, bytes] | None = None,
    expression: str | None = None,
) -> Path:
    declared = expression if expression is not None else check.expression(ADAPTER, "win_amd64")
    entries: dict[str, bytes] = {
        "pack.json": json.dumps({"schema": 1, "license": declared}).encode(),
        "bin/ovms.exe": b"MZ",
        "bin/openvino.dll": b"ov",
        "licenses/THIRD-PARTY/ovms/zlib.LICENSE.txt": b"zlib",
        f"licenses/{check.WINDOWS_NOTICE}": b"text",
    }
    for notice in check.NOTICES:
        entries[f"licenses/{notice}"] = b"text"
    entries.update(extra or {})
    path = tmp_path / NAME
    with zipfile.ZipFile(path, "w") as archive:
        for entry, data in entries.items():
            if entry in skip:
                continue
            info = zipfile.ZipInfo(entry)
            info.external_attr = _PLAIN
            archive.writestr(info, data)
    return path


def _problems(archive: Path) -> list[str]:
    return check.problems(archive, "win_amd64", ADAPTER)


def test_a_good_windows_pack_has_no_problem(tmp_path: Path) -> None:
    assert _problems(_pack(tmp_path)) == []


def test_the_pack_written_from_the_repack_has_no_problem(tmp_path: Path) -> None:
    tree, _ = _tree(tmp_path)
    (tree / "licenses" / check.WINDOWS_NOTICE).write_bytes(b"text")
    licence = check.expression(ADAPTER, "win_amd64")
    pack = pack_archive.Pack("ovms", VERSION, 1, "windows-x86_64", None, "openvino", licence)
    archive = pack_archive.write(tree, tmp_path / "out", pack)
    assert archive.name == NAME
    assert _problems(archive) == []


@pytest.mark.parametrize(
    ("kwargs", "text"),
    [
        ({"skip": ("bin/ovms.exe",)}, "no bin/ovms.exe"),
        ({"skip": ("bin/openvino.dll",)}, "'openvino' in bin"),
        ({"skip": (f"licenses/{check.WINDOWS_NOTICE}",)}, check.WINDOWS_NOTICE),
        ({"skip": ("licenses/NOTICE-libgit2",)}, "NOTICE-libgit2"),
        ({"expression": ovms._LICENCES[0]}, "states the licence"),
        ({"skip": ("pack.json",)}, "no pack.json"),
        ({"extra": {"bin/espeak-ng.dll": b"x"}}, "espeak-ng.dll is left out"),
        (
            {"extra": {"licenses/THIRD-PARTY/ovms/ffmpeg-license.txt": b"x"}},
            "ffmpeg-license.txt is left out",
        ),
    ],
)
def test_a_windows_pack_that_lacks_something_is_named_by_the_problem(
    tmp_path: Path, kwargs: dict[str, object], text: str
) -> None:
    assert any(text in line for line in _problems(_pack(tmp_path, **kwargs)))  # type: ignore[arg-type]


@pytest.mark.parametrize("name", FFMPEG_LIBRARIES)
def test_an_ffmpeg_library_in_a_windows_pack_is_named(tmp_path: Path, name: str) -> None:
    archive = _pack(tmp_path, extra={f"bin/{name}": b"x"})
    assert any(name in line and "left out of the pack" in line for line in _problems(archive))


def test_a_windows_pack_needs_no_separate_shared_library_of_the_server(tmp_path: Path) -> None:
    assert not any("ovms_shared" in p for p in _problems(_pack(tmp_path)))


def test_the_windows_expression_is_the_adapter_terms_and_the_runtime_term() -> None:
    assert check.expression(ADAPTER, "win_amd64") == ovms._WINDOWS_LICENCES[0]
    assert check.expression(ADAPTER, "manylinux_2_35_x86_64") == ovms._LICENCES[0]
    assert ovms._WINDOWS_LICENCES[0].startswith(ovms._LICENCES[0])
    assert ovms._WINDOWS_LICENCES[0].endswith(ovms._WINDOWS_TERM)
    assert check._pins(ADAPTER)["_WINDOWS_TERM"] == ovms._WINDOWS_TERM


def test_the_checker_reads_the_windows_libraries_of_the_adapter() -> None:
    assert check._pins(ADAPTER)["_WINDOWS_PACK_LIBRARIES"] == ["openvino"]
    assert ovms._WINDOWS_PACK_LIBRARIES == ["openvino"]


def test_main_prints_the_windows_expression_for_the_build(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert check.main(["x", "expression", str(ADAPTER), "win_amd64"]) == 0
    assert capsys.readouterr().out == f"{ovms._WINDOWS_LICENCES[0]}\n"


def test_main_checks_a_windows_pack(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert check.main(["x", "pack", str(_pack(tmp_path)), "win_amd64", str(ADAPTER)]) == 0
    assert capsys.readouterr().out == "OK\n"


def test_the_pin_file_names_the_windows_archive_and_the_platform_tag() -> None:
    assert "OVMS_WINDOWS_ARCHIVE=ovms_windows_2026.4.1_python_off.zip\n" in PIN
    assert "OVMS_WINDOWS_PLATFORM=win_amd64\n" in PIN
    (digest,) = re.findall(r"^OVMS_WINDOWS_ARCHIVE_SHA256=([0-9a-f]{64})$", PIN, re.MULTILINE)
    assert digest
