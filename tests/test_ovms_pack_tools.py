"""The scripts of the OpenVINO Model Server pack: the repack of the archive and the pack check."""

from __future__ import annotations

import importlib.util
import io
import json
import os
import stat
import sys
import tarfile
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
NAME = f"ovms-{VERSION}-1-linux-x86_64-openvino.tar.gz"
PLATFORM = "manylinux_2_35_x86_64"
_EXECUTABLE = 0o755
_PLAIN = 0o644
_EPOCH = 1_700_000_000


def _load(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, TOOLS / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


repack = _load("repack_ovms")
check = _load("check_ovms_pack")
pack_archive = check.pack_archive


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
        "licenses/LICENSE-ovms",
        "licenses/NOTICE-libgit2",
        "licenses/NOTICE-ittnotify-GPL-2.0",
        "licenses/NOTICE-INTEL-IPP",
        "licenses/NOTICE-OpenSSL",
        "licenses/THIRD-PARTY/ovms/zlib.LICENSE.txt",
        "bin/ovms",
        "lib/libopenvino.so.2641",
        "lib/libopenvino.so.2026.4.1",
        "lib/libovms_shared.so",
        "lib/libopenvino_ir_frontend.so",
        "lib/libopenvino_ir_frontend.so.2641",
        "lib/libopenvino_ir_frontend.so.2026.4.1",
    }
    assert (tree / "licenses/NOTICE-libgit2").read_bytes() == b"git"
    assert (tree / "lib/libopenvino.so.2026.4.1").read_bytes() == b"ov"


def test_repack_copies_each_link_as_a_real_file(tmp_path: Path) -> None:
    tree, _ = _tree(tmp_path)
    assert not any(p.is_symlink() for p in tree.rglob("*"))


def test_the_server_is_executable_and_the_libraries_are_not(tmp_path: Path) -> None:
    tree, _ = _tree(tmp_path)
    mode = (tree / "bin/ovms").stat().st_mode
    assert mode & stat.S_IXUSR or os.name == "nt"
    lib = (tree / "lib/libovms_shared.so").stat().st_mode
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


def _pack(
    tmp_path: Path,
    skip: tuple[str, ...] = (),
    extra: dict[str, tuple[bytes, int]] | None = None,
    expression: str | None = None,
    server_mode: int = _EXECUTABLE,
    links: tuple[str, ...] = (),
) -> Path:
    declared = expression if expression is not None else check.expression(ADAPTER)
    entries: dict[str, tuple[bytes, int]] = {
        "pack.json": (json.dumps({"schema": 1, "license": declared}).encode(), _PLAIN),
        "bin/ovms": (b"\x7fELF", server_mode),
        "lib/libopenvino.so.2641": (b"ov", _PLAIN),
        "lib/libovms_shared.so": (b"sh", _PLAIN),
        "licenses/THIRD-PARTY/ovms/zlib.LICENSE.txt": (b"zlib", _PLAIN),
    }
    for notice in check.NOTICES:
        entries[f"licenses/{notice}"] = (b"text", _PLAIN)
    entries.update(extra or {})
    path = tmp_path / NAME
    with tarfile.open(path, "w:gz") as tar:
        for entry, (data, mode) in entries.items():
            if entry in skip:
                continue
            info = tarfile.TarInfo(entry)
            info.size, info.mode = len(data), mode
            tar.addfile(info, io.BytesIO(data))
        for entry in links:
            info = tarfile.TarInfo(entry)
            info.type, info.linkname = tarfile.SYMTYPE, "libovms_shared.so"
            tar.addfile(info)
    return path


def _problems(archive: Path) -> list[str]:
    return check.problems(archive, PLATFORM, ADAPTER)


def test_a_good_pack_has_no_problem(tmp_path: Path) -> None:
    assert _problems(_pack(tmp_path)) == []


def test_the_pack_written_from_the_repack_has_no_problem(tmp_path: Path) -> None:
    tree, _ = _tree(tmp_path)
    pack = pack_archive.Pack(
        "ovms", VERSION, 1, "linux-x86_64", "2.35", "openvino", check.expression(ADAPTER)
    )
    archive = pack_archive.write(tree, tmp_path / "out", pack)
    assert archive.name == NAME
    if sys.platform != "win32":  # Windows has no exec bit
        assert _problems(archive) == []


def test_the_pinned_expression_is_the_one_of_the_adapter() -> None:
    assert check.expression(ADAPTER) == ovms._LICENCES[0]


def test_the_pin_file_agrees_with_the_adapter_and_the_platform() -> None:
    assert f"OVMS_VERSION={ovms._VERSION}\n" in PIN
    assert f"OVMS_PLATFORM={PLATFORM}\n" in PIN
    assert "OVMS_BACKEND=openvino\n" in PIN


@pytest.mark.parametrize(
    ("kwargs", "text"),
    [
        ({"skip": ("bin/ovms",)}, "no bin/ovms"),
        ({"server_mode": _PLAIN}, "not an executable"),
        ({"skip": ("lib/libopenvino.so.2641",)}, "'openvino'"),
        ({"skip": ("lib/libovms_shared.so",)}, "'ovms_shared'"),
        ({"skip": ("licenses/NOTICE-libgit2",)}, "NOTICE-libgit2"),
        ({"skip": ("licenses/LICENSE-ovms",)}, "LICENSE-ovms"),
        ({"skip": ("licenses/THIRD-PARTY/ovms/zlib.LICENSE.txt",)}, "THIRD-PARTY/ovms"),
        ({"expression": "MIT"}, "states the licence"),
        ({"skip": ("pack.json",)}, "no pack.json"),
        ({"extra": {"licenses/NOTICE-libgit2": (b"", _PLAIN)}}, "NOTICE-libgit2"),
        ({"extra": {"lib/libespeak-ng.so.1": (b"x", _PLAIN)}}, "left out of the pack"),
        (
            {"extra": {"licenses/THIRD-PARTY/ovms/ngsolve.LICENSE.txt": (b"x", _PLAIN)}},
            "left out of the pack",
        ),
        ({"links": ("lib/libx.so",)}, "is a link"),
        (
            {"extra": {"lib/libavcodec.so.61": (b"x", _PLAIN)}},
            "libavcodec.so.61 is left out of the pack",
        ),
        (
            {"extra": {"lib/libswresample.so": (b"x", _PLAIN)}},
            "libswresample.so is left out of the pack",
        ),
    ],
)
def test_a_pack_that_lacks_something_is_named_by_the_problem(
    tmp_path: Path, kwargs: dict[str, object], text: str
) -> None:
    assert any(text in line for line in _problems(_pack(tmp_path, **kwargs)))  # type: ignore[arg-type]


def test_an_adapter_without_the_pins_is_refused(tmp_path: Path) -> None:
    adapter = tmp_path / "adapter.py"
    adapter.write_text("_VERSION = '1'\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="_LICENCES, _WINDOWS_TERM, _PACK_LIBRARIES"):
        check.expression(adapter)


def test_main_prints_ok_or_the_problems(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    args = ["x", "pack", str(_pack(tmp_path)), PLATFORM, str(ADAPTER)]
    assert check.main(args) == 0
    assert capsys.readouterr().out == "OK\n"
    _pack(tmp_path, expression="MIT")
    assert check.main(args) == 1
    assert "states the licence" in capsys.readouterr().err


def test_main_prints_the_expression_for_the_build(capsys: pytest.CaptureFixture[str]) -> None:
    assert check.main(["x", "expression", str(ADAPTER)]) == 0
    assert capsys.readouterr().out == f"{ovms._LICENCES[0]}\n"


def test_main_refuses_a_wrong_call() -> None:
    with pytest.raises(SystemExit, match="Usage"):
        check.main(["x", "pack"])


def _pin(key: str) -> str:
    (line,) = (line for line in PIN.splitlines() if line.startswith(f"{key}="))
    return line.split("=", 1)[1]


def _linux_cell() -> dict[str, Any]:
    (cell,) = (c for c in pack_cells("ovms") if c["platform"] == _pin("OVMS_PLATFORM"))
    return cell


def test_the_ovms_cell_builds_the_version_the_backend_and_the_platform_of_the_pin_file() -> None:
    cell = _linux_cell()
    assert _pin("OVMS_VERSION") == VERSION
    assert not {"WHEEL_VERSION", "PACK_VERSION"} & set(pack_pins("ovms"))
    assert (cell["backend"], cell["platform"]) == (_pin("OVMS_BACKEND"), _pin("OVMS_PLATFORM"))


def test_the_ovms_cell_declares_the_licence_expression_of_the_adapter() -> None:
    assert [_linux_cell()["license"]] == ovms._LICENCES


def test_the_ovms_cell_builds_no_number_below_a_published_wheel_of_its_name() -> None:
    """A cell with no row in the shipped record fails here: the publish makes the row."""
    cell = _linux_cell()
    builds = [(cell["cell"], cell["backend"], cell["platform"], cell["build_number"])]
    assert cells_below_the_record("lilbee_engine_ovms", VERSION, builds) == []
