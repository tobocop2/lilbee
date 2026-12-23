"""The scripts of the Lemonade pack: the repack of the archive and the wheel check."""

from __future__ import annotations

import importlib.util
import io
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
NAME = f"lilbee_engine_lemonade-{VERSION}-1.npu-py3-none-{LINUX}.whl"
WINDOWS_NAME = f"lilbee_engine_lemonade-{VERSION}-1.npu-py3-none-win_amd64.whl"
DIST = f"lilbee_engine_lemonade-{VERSION}.dist-info"
PACKAGE = "lilbee_engine_lemonade"
_EXECUTABLE = (stat.S_IFREG | 0o755) << 16
_PLAIN = (stat.S_IFREG | 0o644) << 16
_LINK = (stat.S_IFLNK | 0o777) << 16
_EPOCH = 1_700_000_000
_RESOURCES = ("backend_versions.json", "defaults.json", "server_models.json")


def _load(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, TOOLS / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


repack = _load("repack_lemonade")
check = _load("check_lemonade_wheel")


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
    return {f"THIRD-PARTY/lemonade/{name}" for name in check.LIBRARY_LICENCES}


def test_repack_places_the_server_the_resources_and_the_notices(tmp_path: Path) -> None:
    tree = tmp_path / "tree"
    assert repack.repack(_tar(tmp_path / "a.tar.gz", _files()), tree) == _EPOCH
    assert _relative(tree) == {
        "LICENSE-lemonade",
        f"{PACKAGE}/bin/lemond",
        *(f"{PACKAGE}/bin/resources/{name}" for name in _RESOURCES),
        *_licence_files(),
    }
    assert (tree / PACKAGE / "bin" / "lemond").read_bytes() == b"server"


def test_repack_drops_the_command_line_client(tmp_path: Path) -> None:
    tree = tmp_path / "tree"
    repack.repack(_tar(tmp_path / "a.tar.gz", _files()), tree)
    assert not any(p.name.startswith("lemonade") for p in tree.rglob("*") if p.is_file())


def test_the_server_is_executable_and_the_resources_are_not(tmp_path: Path) -> None:
    tree = tmp_path / "tree"
    repack.repack(_tar(tmp_path / "a.tar.gz", _files()), tree)
    server = tree / PACKAGE / "bin" / "lemond"
    resource = tree / PACKAGE / "bin" / "resources" / "defaults.json"
    assert server.is_file() and resource.is_file()
    if sys.platform != "win32":  # Windows has no exec bit
        assert server.stat().st_mode & stat.S_IXUSR
        assert not resource.stat().st_mode & stat.S_IXUSR


def test_repack_reads_the_windows_zip(tmp_path: Path) -> None:
    tree = tmp_path / "tree"
    files = _files("lemond.exe", "lemonade.exe")
    assert repack.repack(_zip(tmp_path / "a.zip", files), tree) > 0
    assert f"{PACKAGE}/bin/lemond.exe" in _relative(tree)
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


def _wheel(
    tmp_path: Path,
    name: str = NAME,
    skip: tuple[str, ...] = (),
    extra: dict[str, tuple[bytes, int]] | None = None,
    expression: str | None = None,
    server_mode: int = _EXECUTABLE,
    windows: bool = False,
) -> Path:
    declared = expression if expression is not None else check.expression(ADAPTER)
    tool = f"{PACKAGE}/bin/lemond" + (".exe" if windows else "")
    entries: dict[str, tuple[bytes, int]] = {
        tool: (b"server", server_mode),
        f"{DIST}/METADATA": (f"License-Expression: {declared}\n".encode(), _PLAIN),
        f"{DIST}/licenses/LICENSE-lemonade": (b"text", _PLAIN),
    }
    for resource in _RESOURCES:
        entries[f"{PACKAGE}/bin/resources/{resource}"] = (b"{}", _PLAIN)
    for licence in check.LIBRARY_LICENCES:
        entries[f"{DIST}/licenses/THIRD-PARTY/lemonade/{licence}"] = (b"text", _PLAIN)
    if not windows:
        entries[f"{PACKAGE}/lib/libdrm_amdgpu.so.1"] = (b"lib", _PLAIN)
        entries[f"{DIST}/licenses/THIRD-PARTY/libdrm/copyright"] = (b"text", _PLAIN)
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


def _problems(wheel: Path, platform: str = LINUX, version: str = VERSION) -> list[str]:
    return check.problems(wheel, version, "1.npu", platform, ADAPTER)


def test_a_good_wheel_has_no_problem(tmp_path: Path) -> None:
    assert _problems(_wheel(tmp_path)) == []


def test_a_good_windows_wheel_has_no_problem(tmp_path: Path) -> None:
    wheel = _wheel(tmp_path, WINDOWS_NAME, server_mode=_PLAIN, windows=True)
    assert _problems(wheel, "win_amd64") == []


def test_the_pinned_expression_is_the_one_of_the_adapter() -> None:
    assert check.expression(ADAPTER) == lemonade._LICENCES[0]


def test_the_pin_file_agrees_with_the_adapter_and_the_wheel_name() -> None:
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
        ({"name": "lilbee_engine_lemonade-2026.44.1-1.cpu-py3-none-any.whl"}, "wrong name"),
        ({"skip": (f"{PACKAGE}/bin/lemond",)}, f"no {PACKAGE}/bin/lemond"),
        ({"server_mode": _PLAIN}, "not an executable"),
        ({"skip": (f"{PACKAGE}/lib/libdrm_amdgpu.so.1",)}, "'drm_amdgpu'"),
        ({"skip": (f"{PACKAGE}/bin/resources/defaults.json",)}, "defaults.json"),
        ({"skip": (f"{DIST}/licenses/LICENSE-lemonade",)}, "LICENSE-lemonade"),
        ({"skip": (f"{DIST}/licenses/THIRD-PARTY/lemonade/curl.LICENSE",)}, "curl.LICENSE"),
        ({"skip": (f"{DIST}/licenses/THIRD-PARTY/libdrm/copyright",)}, "libdrm/copyright"),
        ({"expression": "MIT"}, "states the licence"),
        ({"extra": {f"{PACKAGE}/lib/libx.so": (b"x", _LINK)}}, "is a link"),
        ({"extra": {f"{PACKAGE}/bin/flm": (b"x", _PLAIN)}}, "FastFlowLM"),
        ({"extra": {f"{PACKAGE}/bin/fastflowlm/x": (b"x", _PLAIN)}}, "FastFlowLM"),
    ],
)
def test_a_wheel_that_lacks_something_is_named_by_the_problem(
    tmp_path: Path, kwargs: dict[str, Any], text: str
) -> None:
    assert any(text in line for line in _problems(_wheel(tmp_path, **kwargs)))


def test_a_windows_wheel_with_a_library_is_a_problem(tmp_path: Path) -> None:
    extra = {f"{PACKAGE}/lib/libdrm_amdgpu.so.1": (b"x", _PLAIN)}
    wheel = _wheel(tmp_path, WINDOWS_NAME, windows=True, extra=extra)
    assert any("Windows pack holds none" in p for p in _problems(wheel, "win_amd64"))


def test_a_windows_wheel_with_no_server_is_a_problem(tmp_path: Path) -> None:
    wheel = _wheel(tmp_path, WINDOWS_NAME, windows=True, skip=(f"{PACKAGE}/bin/lemond.exe",))
    assert any("lemond.exe" in p for p in _problems(wheel, "win_amd64"))


def test_a_wheel_of_another_version_is_a_problem(tmp_path: Path) -> None:
    found = _problems(_wheel(tmp_path), LINUX, "2026.5.0")
    assert found == [f"wrong name {NAME}: expected {NAME.replace(VERSION, '2026.5.0')}"]


def test_a_wheel_with_no_metadata_is_one_problem(tmp_path: Path) -> None:
    path = tmp_path / NAME
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("x", "x")
    assert _problems(path) == ["expected one METADATA file, found 0"]


def test_an_adapter_without_the_pins_is_refused(tmp_path: Path) -> None:
    adapter = tmp_path / "adapter.py"
    adapter.write_text("_VERSION = '1'\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="_LICENCES, _PACK_LIBRARIES"):
        check.expression(adapter)


def test_main_prints_ok_or_the_problems(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    good = _wheel(tmp_path)
    args = ["x", "wheel", str(good), VERSION, "1.npu", LINUX, str(ADAPTER)]
    assert check.main(args) == 0
    assert capsys.readouterr().out == "OK\n"
    bad = _wheel(tmp_path, "lilbee_engine_lemonade-9-1.npu-py3-none-any.whl")
    assert check.main([*args[:2], str(bad), *args[3:]]) == 1
    assert "wrong name" in capsys.readouterr().err


def test_main_prints_the_expression_for_the_build(capsys: pytest.CaptureFixture[str]) -> None:
    assert check.main(["x", "expression", str(ADAPTER)]) == 0
    assert capsys.readouterr().out == f"{lemonade._LICENCES[0]}\n"


def test_main_refuses_a_wrong_call() -> None:
    with pytest.raises(SystemExit, match="Usage"):
        check.main(["x", "wheel"])


def _pin(key: str) -> str:
    (line,) = (line for line in PIN.splitlines() if line.startswith(f"{key}="))
    return line.split("=", 1)[1]


def _cell(platform_key: str) -> dict[str, Any]:
    (cell,) = (c for c in pack_cells("lemonade") if c["platform"] == _pin(platform_key))
    return cell


def test_the_cells_build_the_version_the_backend_and_the_platforms_of_the_pin_file() -> None:
    assert pack_pins("lemonade")["WHEEL_VERSION"] == _pin("LEMONADE_VERSION") == VERSION
    for key in ("LEMONADE_PLATFORM", "LEMONADE_WINDOWS_PLATFORM"):
        assert _cell(key)["backend"] == _pin("LEMONADE_BACKEND")


def test_both_lemonade_cells_declare_the_licence_expression_of_the_adapter() -> None:
    for key in ("LEMONADE_PLATFORM", "LEMONADE_WINDOWS_PLATFORM"):
        assert [_cell(key)["license"]] == lemonade._LICENCES
