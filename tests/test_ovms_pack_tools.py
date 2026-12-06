"""The scripts of the OpenVINO Model Server pack: the repack of the archive and the wheel check."""

from __future__ import annotations

import importlib.util
import io
import os
import stat
import tarfile
import zipfile
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from lilbee.providers.fleet.engines import ovms
from tests._pack_workflow import cells_below_the_record, pack_cells, pack_pins

TOOLS = Path(__file__).resolve().parents[1] / "tools" / "wheel-build"
ADAPTER = Path(ovms.__file__)
PIN = (Path(__file__).resolve().parents[1] / "engines" / "ovms.env").read_text(encoding="utf-8")
VERSION = "2026.4.1"
NAME = f"lilbee_engine_ovms-{VERSION}-1.openvino-py3-none-manylinux_2_35_x86_64.whl"
DIST = f"lilbee_engine_ovms-{VERSION}.dist-info"
_EXECUTABLE = (stat.S_IFREG | 0o755) << 16
_PLAIN = (stat.S_IFREG | 0o644) << 16
_LINK = (stat.S_IFLNK | 0o777) << 16
_EPOCH = 1_700_000_000


def _load(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, TOOLS / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


repack = _load("repack_ovms")
check = _load("check_ovms_wheel")


def _archive(path: Path, files: dict[str, bytes], links: dict[str, str] | None = None) -> Path:
    with tarfile.open(path, "w:gz") as tar:
        for name, data in files.items():
            info = tarfile.TarInfo(f"ovms/{name}")
            info.size = len(data)
            info.mtime = _EPOCH
            tar.addfile(info, io.BytesIO(data))
        for name, target in (links or {}).items():
            info = tarfile.TarInfo(f"ovms/{name}")
            info.type = tarfile.SYMTYPE
            info.linkname = target
            info.mtime = _EPOCH
            tar.addfile(info)
    return path


def _files() -> dict[str, bytes]:
    return {
        "LICENSE": b"Apache",
        "bin/ovms": b"bin",
        "lib/libopenvino.so.2641": b"ov",
        "lib/libovms_shared.so": b"shared",
        "lib/libopenvino_ir_frontend.so.2641": b"ir",
        "lib/libespeak-ng.so.1": b"gpl",
        "include/ovms.h": b"h",
        "share/espeak-ng-data/en": b"d",
        "metadata.json": b"{}",
        "thirdparty-licenses/libgt2.LICENSE.txt": b"git",
        "thirdparty-licenses/ittnotify-GPL-2.0-only.txt": b"gpl2",
        "thirdparty-licenses/ippicv-EULA.txt": b"ipp",
        "thirdparty-licenses/boringssl.LICENSE.txt": b"ssl",
        "thirdparty-licenses/espeak-ng.LICENSE.txt": b"wrong",
        "thirdparty-licenses/ngsolve.LICENSE.txt": b"ngs",
        "thirdparty-licenses/zlib.LICENSE.txt": b"zlib",
    }


def _links() -> dict[str, str]:
    return {
        "lib/libopenvino.so": "libopenvino.so.2641",
        "lib/libopenvino.so.2026.4.1": "libopenvino.so.2641",
        "lib/libopenvino_ir_frontend.so": "libopenvino_ir_frontend.so.2641",
        "lib/libopenvino_ir_frontend.so.2026.4.1": "libopenvino_ir_frontend.so.2641",
    }


def _tree(tmp_path: Path, files: dict[str, bytes] | None = None) -> tuple[Path, int]:
    archive = _archive(tmp_path / "a.tar.gz", files or _files(), _links())
    tree = tmp_path / "tree"
    return tree, repack.repack(archive, tree)


def _relative(tree: Path) -> set[str]:
    return {p.relative_to(tree).as_posix() for p in tree.rglob("*") if p.is_file()}


def test_repack_places_the_server_the_libraries_and_the_notices(tmp_path: Path) -> None:
    tree, epoch = _tree(tmp_path)
    assert epoch == _EPOCH
    assert _relative(tree) == {
        "LICENSE-ovms",
        "NOTICE-libgit2",
        "NOTICE-ittnotify-GPL-2.0",
        "NOTICE-INTEL-IPP",
        "NOTICE-OpenSSL",
        "THIRD-PARTY/ovms/zlib.LICENSE.txt",
        "lilbee_engine_ovms/bin/ovms",
        "lilbee_engine_ovms/lib/libopenvino.so.2641",
        "lilbee_engine_ovms/lib/libopenvino.so.2026.4.1",
        "lilbee_engine_ovms/lib/libovms_shared.so",
        "lilbee_engine_ovms/lib/libopenvino_ir_frontend.so",
        "lilbee_engine_ovms/lib/libopenvino_ir_frontend.so.2641",
        "lilbee_engine_ovms/lib/libopenvino_ir_frontend.so.2026.4.1",
    }
    assert (tree / "NOTICE-libgit2").read_bytes() == b"git"
    assert (tree / "lilbee_engine_ovms/lib/libopenvino.so.2026.4.1").read_bytes() == b"ov"


def test_repack_copies_each_link_as_a_real_file(tmp_path: Path) -> None:
    tree, _ = _tree(tmp_path)
    assert not any(p.is_symlink() for p in tree.rglob("*"))


def test_the_server_is_executable_and_the_libraries_are_not(tmp_path: Path) -> None:
    tree, _ = _tree(tmp_path)
    mode = (tree / "lilbee_engine_ovms/bin/ovms").stat().st_mode
    assert mode & stat.S_IXUSR or os.name == "nt"
    lib = (tree / "lilbee_engine_ovms/lib/libovms_shared.so").stat().st_mode
    assert not lib & stat.S_IXUSR


@pytest.mark.parametrize(
    ("name", "kept"),
    [
        ("libopencv_core.so", False),
        ("libtbb.so", False),
        ("libopenvino_ir_frontend.so", True),
        ("libopenvino_onnx_frontend.so", True),
        ("libopenvino.so.2641", True),
    ],
)
def test_only_a_development_link_that_is_no_frontend_is_dropped(name: str, kept: bool) -> None:
    assert (not repack.is_development_link(name)) is kept


@pytest.mark.parametrize("name", ["include/ovms.h", "share/espeak-ng-data/en", "metadata.json"])
def test_repack_leaves_out_what_the_pack_does_not_run(tmp_path: Path, name: str) -> None:
    tree, _ = _tree(tmp_path)
    assert not any(name.split("/")[-1] == p.name for p in tree.rglob("*"))


def test_repack_leaves_out_the_speech_library_and_the_two_licence_files(tmp_path: Path) -> None:
    tree, _ = _tree(tmp_path)
    names = " ".join(_relative(tree)).lower()
    assert "espeak" not in names
    assert "ngsolve" not in names


def test_repack_refuses_a_file_it_does_not_know(tmp_path: Path) -> None:
    files = _files() | {"python/x.py": b"x"}
    with pytest.raises(SystemExit, match=r"python/x\.py"):
        _tree(tmp_path, files)


def test_repack_refuses_a_link_outside_lib(tmp_path: Path) -> None:
    archive = _archive(tmp_path / "a.tar.gz", _files(), {"bin/other": "ovms"})
    with pytest.raises(SystemExit, match="link outside lib"):
        repack.repack(archive, tmp_path / "tree")


def test_repack_refuses_an_archive_without_the_server(tmp_path: Path) -> None:
    files = {k: v for k, v in _files().items() if k != "bin/ovms"}
    with pytest.raises(SystemExit, match="no bin/ovms"):
        _tree(tmp_path, files)


def test_repack_refuses_a_server_that_is_a_link(tmp_path: Path) -> None:
    files = {k: v for k, v in _files().items() if k != "bin/ovms"}
    archive = _archive(tmp_path / "a.tar.gz", files, {"bin/ovms": "../lib/libovms_shared.so"})
    with pytest.raises(SystemExit, match="is a link outside lib"):
        repack.repack(archive, tmp_path / "tree")


def test_repack_refuses_an_archive_that_is_no_tar_or_zip(tmp_path: Path) -> None:
    with pytest.raises(SystemExit, match=r"only a tar\.gz or a zip archive"):
        repack.repack(tmp_path / "ovms.7z", tmp_path / "tree")


def test_main_prints_the_time_of_the_server(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    archive = _archive(tmp_path / "a.tar.gz", _files(), _links())
    assert repack.main(["x", str(archive), str(tmp_path / "tree")]) == 0
    assert capsys.readouterr().out == f"SOURCE_DATE_EPOCH={_EPOCH}\n"


def test_main_prints_usage_for_a_wrong_call(capsys: pytest.CaptureFixture[str]) -> None:
    assert repack.main(["x"]) == 2
    assert "Usage: repack_ovms.py" in capsys.readouterr().err


def _wheel(
    tmp_path: Path,
    name: str = NAME,
    skip: tuple[str, ...] = (),
    extra: dict[str, tuple[bytes, int]] | None = None,
    expression: str | None = None,
    server_mode: int = _EXECUTABLE,
) -> Path:
    declared = expression if expression is not None else check.expression(ADAPTER)
    entries: dict[str, tuple[bytes, int]] = {
        "lilbee_engine_ovms/bin/ovms": (b"\x7fELF", server_mode),
        "lilbee_engine_ovms/lib/libopenvino.so.2641": (b"ov", _PLAIN),
        "lilbee_engine_ovms/lib/libovms_shared.so": (b"sh", _PLAIN),
        f"{DIST}/METADATA": (f"License-Expression: {declared}\n".encode(), _PLAIN),
        f"{DIST}/licenses/THIRD-PARTY/ovms/zlib.LICENSE.txt": (b"zlib", _PLAIN),
    }
    for notice in check.NOTICES:
        entries[f"{DIST}/licenses/{notice}"] = (b"text", _PLAIN)
    entries.update(extra or {})
    path = tmp_path / name
    with zipfile.ZipFile(path, "w") as archive:
        for entry, (data, mode) in entries.items():
            if entry in skip:
                continue
            info = zipfile.ZipInfo(entry)
            info.external_attr = mode
            archive.writestr(info, data)
    return path


def _problems(wheel: Path, version: str = VERSION) -> list[str]:
    return check.problems(wheel, version, "1.openvino", "manylinux_2_35_x86_64", ADAPTER)


def test_a_good_wheel_has_no_problem(tmp_path: Path) -> None:
    assert _problems(_wheel(tmp_path)) == []


def test_the_pinned_expression_is_the_one_of_the_adapter() -> None:
    assert check.expression(ADAPTER) == ovms._LICENCES[0]


def test_the_pin_file_agrees_with_the_adapter_and_the_wheel_name() -> None:
    assert f"OVMS_VERSION={ovms._VERSION}\n" in PIN
    assert "OVMS_PLATFORM=manylinux_2_35_x86_64\n" in PIN
    assert "OVMS_BACKEND=openvino\n" in PIN


@pytest.mark.parametrize(
    ("kwargs", "text"),
    [
        ({"name": "lilbee_engine_ovms-2026.4.1-1.cpu-py3-none-any.whl"}, "wrong name"),
        ({"skip": ("lilbee_engine_ovms/bin/ovms",)}, "no lilbee_engine_ovms/bin/ovms"),
        ({"server_mode": _PLAIN}, "not an executable"),
        ({"skip": ("lilbee_engine_ovms/lib/libopenvino.so.2641",)}, "'openvino'"),
        ({"skip": ("lilbee_engine_ovms/lib/libovms_shared.so",)}, "'ovms_shared'"),
        ({"skip": (f"{DIST}/licenses/NOTICE-libgit2",)}, "NOTICE-libgit2"),
        ({"skip": (f"{DIST}/licenses/LICENSE-ovms",)}, "LICENSE-ovms"),
        ({"skip": (f"{DIST}/licenses/THIRD-PARTY/ovms/zlib.LICENSE.txt",)}, "THIRD-PARTY/ovms"),
        ({"expression": "MIT"}, "states the licence"),
        ({"extra": {f"{DIST}/licenses/NOTICE-libgit2": (b"", _PLAIN)}}, "NOTICE-libgit2"),
        (
            {"extra": {"lilbee_engine_ovms/lib/libespeak-ng.so.1": (b"x", _PLAIN)}},
            "left out of the pack",
        ),
        (
            {"extra": {f"{DIST}/licenses/THIRD-PARTY/ovms/ngsolve.LICENSE.txt": (b"x", _PLAIN)}},
            "left out of the pack",
        ),
        ({"extra": {"lilbee_engine_ovms/lib/libx.so": (b"libovms", _LINK)}}, "is a link"),
        (
            {"extra": {"lilbee_engine_ovms/lib/libavcodec.so.61": (b"x", _PLAIN)}},
            "libavcodec.so.61 is left out of the pack",
        ),
        (
            {"extra": {"lilbee_engine_ovms/lib/libswresample.so": (b"x", _PLAIN)}},
            "libswresample.so is left out of the pack",
        ),
    ],
)
def test_a_wheel_that_lacks_something_is_named_by_the_problem(
    tmp_path: Path, kwargs: dict[str, object], text: str
) -> None:
    assert any(text in line for line in _problems(_wheel(tmp_path, **kwargs)))  # type: ignore[arg-type]


def test_a_version_that_the_adapter_does_not_pin_is_a_problem(tmp_path: Path) -> None:
    name = NAME.replace(VERSION, "2026.5.0")
    assert any("adapter pins version" in p for p in _problems(_wheel(tmp_path, name), "2026.5.0"))


def test_a_wheel_with_no_metadata_is_one_problem(tmp_path: Path) -> None:
    path = tmp_path / NAME
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("x", "x")
    assert _problems(path) == ["expected one METADATA file, found 0"]


def test_an_adapter_without_the_pins_is_refused(tmp_path: Path) -> None:
    adapter = tmp_path / "adapter.py"
    adapter.write_text("_VERSION = '1'\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="_LICENCES, _WINDOWS_TERM, _PACK_LIBRARIES"):
        check.expression(adapter)


def test_main_prints_ok_or_the_problems(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    good = _wheel(tmp_path)
    args = ["x", "wheel", str(good), VERSION, "1.openvino", "manylinux_2_35_x86_64", str(ADAPTER)]
    assert check.main(args) == 0
    assert capsys.readouterr().out == "OK\n"
    bad = _wheel(tmp_path, "lilbee_engine_ovms-9-1.openvino-py3-none-any.whl")
    assert check.main([*args[:2], str(bad), *args[3:]]) == 1
    assert "wrong name" in capsys.readouterr().err


def test_main_prints_the_expression_for_the_build(capsys: pytest.CaptureFixture[str]) -> None:
    assert check.main(["x", "expression", str(ADAPTER)]) == 0
    assert capsys.readouterr().out == f"{ovms._LICENCES[0]}\n"


def test_main_refuses_a_wrong_call() -> None:
    with pytest.raises(SystemExit, match="Usage"):
        check.main(["x", "wheel"])


def _pin(key: str) -> str:
    (line,) = (line for line in PIN.splitlines() if line.startswith(f"{key}="))
    return line.split("=", 1)[1]


def _linux_cell() -> dict[str, Any]:
    (cell,) = (c for c in pack_cells("ovms") if c["platform"] == _pin("OVMS_PLATFORM"))
    return cell


def test_the_ovms_cell_builds_the_version_the_backend_and_the_platform_of_the_pin_file() -> None:
    cell = _linux_cell()
    assert pack_pins("ovms")["WHEEL_VERSION"] == _pin("OVMS_VERSION") == VERSION
    assert (cell["backend"], cell["platform"]) == (_pin("OVMS_BACKEND"), _pin("OVMS_PLATFORM"))


def test_the_ovms_cell_declares_the_licence_expression_of_the_adapter() -> None:
    assert [_linux_cell()["license"]] == ovms._LICENCES


def test_the_ovms_cell_builds_no_number_below_a_published_wheel_of_its_name() -> None:
    """A cell with no row in the shipped record fails here: the publish makes the row."""
    cell = _linux_cell()
    builds = [(cell["cell"], cell["backend"], cell["platform"], cell["build_number"])]
    assert cells_below_the_record("lilbee_engine_ovms", VERSION, builds) == []
