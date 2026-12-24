"""The scripts of the Lemonade pack: the repack of the archive and the pack check."""

from __future__ import annotations

import importlib.util
import io
import json
import stat
import sys
import tarfile
import zipfile
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from lilbee.providers.fleet.engines import lemonade
from tests._pack_workflow import pack_cells, pack_pins

TOOLS = Path(__file__).resolve().parents[1] / "tools" / "wheel-build"
ADAPTER = Path(lemonade.__file__)
PIN = (Path(__file__).resolve().parents[1] / "engines" / "lemonade.env").read_text(encoding="utf-8")
VERSION = "2026.44.1"
LINUX = "manylinux_2_38_x86_64"
NAME = f"lemonade-{VERSION}-1-linux-x86_64-npu.tar.gz"
WINDOWS_NAME = f"lemonade-{VERSION}-1-windows-x86_64-npu.zip"
_EXECUTABLE = 0o755
_PLAIN = 0o644
_EPOCH = 1_700_000_000
_RESOURCES = ("backend_versions.json", "defaults.json", "server_models.json")


def _load(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, TOOLS / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


repack = _load("repack_lemonade")
check = _load("check_lemonade_pack")
pack_archive = check.pack_archive


def _files(tool: str = "lemond", client: str = "lemonade") -> dict[str, bytes]:
    files = {
        "LICENSE": b"Apache",
        tool: b"server",
        client: b"client",
    }
    files.update({f"resources/{name}": b"{}" for name in _RESOURCES})
    return files


def _tar(path: Path, files: dict[str, bytes], link: str | None = None) -> Path:
    with tarfile.open(path, "w:gz") as tar:
        for name, data in files.items():
            info = tarfile.TarInfo(f"lemonade-embeddable-{VERSION}/{name}")
            info.size = len(data)
            info.mtime = _EPOCH
            tar.addfile(info, io.BytesIO(data))
        if link is not None:
            info = tarfile.TarInfo(f"lemonade-embeddable-{VERSION}/{link}")
            info.type = tarfile.SYMTYPE
            info.linkname = "lemond"
            info.mtime = _EPOCH
            tar.addfile(info)
    return path


def _zip(path: Path, files: dict[str, bytes]) -> Path:
    with zipfile.ZipFile(path, "w") as archive:
        for name, data in files.items():
            info = zipfile.ZipInfo(f"lemonade-embeddable-{VERSION}/{name}", (2026, 12, 1, 0, 0, 0))
            archive.writestr(info, data)
    return path


def _relative(tree: Path) -> set[str]:
    return {p.relative_to(tree).as_posix() for p in tree.rglob("*") if p.is_file()}


def _licence_files() -> set[str]:
    return {f"licenses/THIRD-PARTY/lemonade/{name}" for name in check.LIBRARY_LICENCES}


def test_repack_places_the_server_the_resources_and_the_notices(tmp_path: Path) -> None:
    tree = tmp_path / "tree"
    assert repack.repack(_tar(tmp_path / "a.tar.gz", _files()), tree) == _EPOCH
    assert _relative(tree) == {
        "licenses/LICENSE-lemonade",
        "bin/lemond",
        *(f"bin/resources/{name}" for name in _RESOURCES),
        *_licence_files(),
    }
    assert (tree / "bin" / "lemond").read_bytes() == b"server"


def test_repack_drops_the_command_line_client(tmp_path: Path) -> None:
    tree = tmp_path / "tree"
    repack.repack(_tar(tmp_path / "a.tar.gz", _files()), tree)
    assert not any(p.name.startswith("lemonade") for p in (tree / "bin").rglob("*") if p.is_file())


def test_the_server_is_executable_and_the_resources_are_not(tmp_path: Path) -> None:
    tree = tmp_path / "tree"
    repack.repack(_tar(tmp_path / "a.tar.gz", _files()), tree)
    server = tree / "bin" / "lemond"
    resource = tree / "bin" / "resources" / "defaults.json"
    assert server.is_file() and resource.is_file()
    if sys.platform != "win32":  # Windows has no exec bit
        assert server.stat().st_mode & stat.S_IXUSR
        assert not resource.stat().st_mode & stat.S_IXUSR


def test_repack_reads_the_windows_zip(tmp_path: Path) -> None:
    tree = tmp_path / "tree"
    files = _files("lemond.exe", "lemonade.exe")
    assert repack.repack(_zip(tmp_path / "a.zip", files), tree) > 0
    assert "bin/lemond.exe" in _relative(tree)
    assert not any(p.name == "lemonade.exe" for p in tree.rglob("*"))


@pytest.mark.parametrize(
    "name",
    ["fastflowlm", "bin/flm", "resources/FastFlowLM.json", "flm.exe", "resources/flm-models.json"],
)
def test_repack_refuses_any_fastflowlm_file(tmp_path: Path, name: str) -> None:
    with pytest.raises(SystemExit, match="FastFlowLM"):
        repack.repack(_tar(tmp_path / "a.tar.gz", _files() | {name: b"x"}), tmp_path / "tree")


def test_repack_refuses_a_file_it_does_not_know(tmp_path: Path) -> None:
    with pytest.raises(SystemExit, match=r"python/x\.py"):
        repack.repack(_tar(tmp_path / "a.tar.gz", _files() | {"python/x.py": b"x"}), tmp_path / "t")


def test_repack_refuses_a_link(tmp_path: Path) -> None:
    archive = _tar(tmp_path / "a.tar.gz", _files(), link="other")
    with pytest.raises(SystemExit, match="link or a special file"):
        repack.repack(archive, tmp_path / "tree")


def test_repack_refuses_an_archive_without_the_server(tmp_path: Path) -> None:
    files = {k: v for k, v in _files().items() if k != "lemond"}
    with pytest.raises(SystemExit, match="no lemond"):
        repack.repack(_tar(tmp_path / "a.tar.gz", files), tmp_path / "tree")


def test_repack_refuses_a_zip_without_the_server(tmp_path: Path) -> None:
    files = {k: v for k, v in _files("lemond.exe", "lemonade.exe").items() if k != "lemond.exe"}
    with pytest.raises(SystemExit, match=r"no lemond\.exe"):
        repack.repack(_zip(tmp_path / "a.zip", files), tmp_path / "tree")


def test_repack_refuses_an_entry_outside_the_root_folder(tmp_path: Path) -> None:
    path = tmp_path / "a.zip"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("lemond.exe", b"x")
    with pytest.raises(SystemExit, match="not inside the root folder"):
        repack.repack(path, tmp_path / "tree")


def test_repack_refuses_an_archive_that_is_no_tar_or_zip(tmp_path: Path) -> None:
    with pytest.raises(SystemExit, match=r"only a tar\.gz or a zip archive"):
        repack.repack(tmp_path / "lemonade.7z", tmp_path / "tree")


def test_the_licence_folder_is_not_empty() -> None:
    assert {p.name for p in repack.LICENCE_FILES.glob("*.LICENSE")} == set(check.LIBRARY_LICENCES)


def test_main_prints_the_time_of_the_server(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    archive = _tar(tmp_path / "a.tar.gz", _files())
    assert repack.main(["x", str(archive), str(tmp_path / "tree")]) == 0
    assert capsys.readouterr().out == f"SOURCE_DATE_EPOCH={_EPOCH}\n"


def test_main_prints_usage_for_a_wrong_call(capsys: pytest.CaptureFixture[str]) -> None:
    assert repack.main(["x"]) == 2
    assert "Usage: repack_lemonade.py" in capsys.readouterr().err


def _pack(
    tmp_path: Path,
    skip: tuple[str, ...] = (),
    extra: dict[str, tuple[bytes, int]] | None = None,
    expression: str | None = None,
    server_mode: int = _EXECUTABLE,
    windows: bool = False,
    links: tuple[str, ...] = (),
) -> Path:
    declared = expression if expression is not None else check.expression(ADAPTER)
    tool = "bin/lemond" + (".exe" if windows else "")
    entries: dict[str, tuple[bytes, int]] = {
        "pack.json": (json.dumps({"schema": 1, "license": declared}).encode(), _PLAIN),
        tool: (b"server", server_mode),
        "licenses/LICENSE-lemonade": (b"text", _PLAIN),
    }
    for resource in _RESOURCES:
        entries[f"bin/resources/{resource}"] = (b"{}", _PLAIN)
    for licence in check.LIBRARY_LICENCES:
        entries[f"licenses/THIRD-PARTY/lemonade/{licence}"] = (b"text", _PLAIN)
    if not windows:
        entries["lib/libdrm_amdgpu.so.1"] = (b"lib", _PLAIN)
        entries["licenses/THIRD-PARTY/libdrm/copyright"] = (b"text", _PLAIN)
    entries.update(extra or {})
    kept = {name: value for name, value in entries.items() if name not in skip}
    if windows:
        path = tmp_path / WINDOWS_NAME
        with zipfile.ZipFile(path, "w") as archive:
            for entry, (data, mode) in kept.items():
                info = zipfile.ZipInfo(entry)
                info.external_attr = (stat.S_IFREG | mode) << 16
                archive.writestr(info, data)
        return path
    path = tmp_path / NAME
    with tarfile.open(path, "w:gz") as tar:
        for entry, (data, mode) in kept.items():
            info = tarfile.TarInfo(entry)
            info.size, info.mode = len(data), mode
            tar.addfile(info, io.BytesIO(data))
        for entry in links:
            info = tarfile.TarInfo(entry)
            info.type, info.linkname = tarfile.SYMTYPE, "libdrm_amdgpu.so.1"
            tar.addfile(info)
    return path


def _problems(archive: Path, platform: str = LINUX) -> list[str]:
    return check.problems(archive, platform, ADAPTER)


def test_a_good_pack_has_no_problem(tmp_path: Path) -> None:
    assert _problems(_pack(tmp_path)) == []


def test_a_good_windows_pack_has_no_problem(tmp_path: Path) -> None:
    archive = _pack(tmp_path, server_mode=_PLAIN, windows=True)
    assert _problems(archive, "win_amd64") == []


def test_the_pack_written_from_the_repack_has_no_problem(tmp_path: Path) -> None:
    tree = tmp_path / "tree"
    repack.repack(_tar(tmp_path / "a.tar.gz", _files()), tree)
    # pack_lemonade.sh adds libdrm from the Ubuntu package.
    for rel in ("lib/libdrm_amdgpu.so.1", "licenses/THIRD-PARTY/libdrm/copyright"):
        (tree / rel).parent.mkdir(parents=True, exist_ok=True)
        (tree / rel).write_bytes(b"x")
    pack = pack_archive.Pack(
        "lemonade", VERSION, 1, "linux-x86_64", "2.38", "npu", check.expression(ADAPTER)
    )
    archive = pack_archive.write(tree, tmp_path / "out", pack)
    assert archive.name == NAME
    if sys.platform != "win32":  # Windows has no exec bit
        assert _problems(archive) == []


def test_the_pinned_expression_is_the_one_of_the_adapter() -> None:
    assert check.expression(ADAPTER) == lemonade._LICENCES[0]


def test_the_pin_file_agrees_with_the_adapter_and_the_platforms() -> None:
    assert f"LEMONADE_VERSION={lemonade._VERSION}\n" in PIN
    assert f"LEMONADE_PLATFORM={LINUX}\n" in PIN
    assert "LEMONADE_WINDOWS_PLATFORM=win_amd64\n" in PIN
    assert "LEMONADE_BACKEND=npu\n" in PIN


def test_the_pin_file_states_why_fastflowlm_is_not_shipped() -> None:
    assert "FastFlowLM" in PIN
    assert "revenue" in PIN


@pytest.mark.parametrize(
    ("kwargs", "text"),
    [
        ({"skip": ("bin/lemond",)}, "no bin/lemond"),
        ({"server_mode": _PLAIN}, "not an executable"),
        ({"skip": ("lib/libdrm_amdgpu.so.1",)}, "'drm_amdgpu'"),
        ({"skip": ("bin/resources/defaults.json",)}, "defaults.json"),
        ({"skip": ("licenses/LICENSE-lemonade",)}, "LICENSE-lemonade"),
        ({"skip": ("licenses/THIRD-PARTY/lemonade/curl.LICENSE",)}, "curl.LICENSE"),
        ({"skip": ("licenses/THIRD-PARTY/libdrm/copyright",)}, "libdrm/copyright"),
        ({"expression": "MIT"}, "states the licence"),
        ({"skip": ("pack.json",)}, "no pack.json"),
        ({"links": ("lib/libx.so",)}, "is a link"),
        ({"extra": {"bin/flm": (b"x", _PLAIN)}}, "FastFlowLM"),
        ({"extra": {"bin/fastflowlm/x": (b"x", _PLAIN)}}, "FastFlowLM"),
    ],
)
def test_a_pack_that_lacks_something_is_named_by_the_problem(
    tmp_path: Path, kwargs: dict[str, Any], text: str
) -> None:
    assert any(text in line for line in _problems(_pack(tmp_path, **kwargs)))


def test_a_windows_pack_with_a_library_is_a_problem(tmp_path: Path) -> None:
    extra = {"lib/libdrm_amdgpu.so.1": (b"x", _PLAIN)}
    archive = _pack(tmp_path, windows=True, extra=extra)
    assert any("Windows pack holds none" in p for p in _problems(archive, "win_amd64"))


def test_a_windows_pack_with_no_server_is_a_problem(tmp_path: Path) -> None:
    archive = _pack(tmp_path, windows=True, skip=("bin/lemond.exe",))
    assert any("lemond.exe" in p for p in _problems(archive, "win_amd64"))


def test_an_adapter_without_the_pins_is_refused(tmp_path: Path) -> None:
    adapter = tmp_path / "adapter.py"
    adapter.write_text("_VERSION = '1'\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="_LICENCES, _PACK_LIBRARIES"):
        check.expression(adapter)


def test_main_prints_ok_or_the_problems(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    args = ["x", "pack", str(_pack(tmp_path)), LINUX, str(ADAPTER)]
    assert check.main(args) == 0
    assert capsys.readouterr().out == "OK\n"
    _pack(tmp_path, expression="MIT")
    assert check.main(args) == 1
    assert "states the licence" in capsys.readouterr().err


def test_main_prints_the_expression_for_the_build(capsys: pytest.CaptureFixture[str]) -> None:
    assert check.main(["x", "expression", str(ADAPTER)]) == 0
    assert capsys.readouterr().out == f"{lemonade._LICENCES[0]}\n"


def test_main_refuses_a_wrong_call() -> None:
    with pytest.raises(SystemExit, match="Usage"):
        check.main(["x", "pack"])


def _pin(key: str) -> str:
    (line,) = (line for line in PIN.splitlines() if line.startswith(f"{key}="))
    return line.split("=", 1)[1]


def _cell(platform_key: str) -> dict[str, Any]:
    (cell,) = (c for c in pack_cells("lemonade") if c["platform"] == _pin(platform_key))
    return cell


def test_the_cells_build_the_version_the_backend_and_the_platforms_of_the_pin_file() -> None:
    assert _pin("LEMONADE_VERSION") == VERSION
    assert not {"WHEEL_VERSION", "PACK_VERSION"} & set(pack_pins("lemonade"))
    for key in ("LEMONADE_PLATFORM", "LEMONADE_WINDOWS_PLATFORM"):
        assert _cell(key)["backend"] == _pin("LEMONADE_BACKEND")


def test_both_lemonade_cells_declare_the_licence_expression_of_the_adapter() -> None:
    for key in ("LEMONADE_PLATFORM", "LEMONADE_WINDOWS_PLATFORM"):
        assert [_cell(key)["license"]] == lemonade._LICENCES
