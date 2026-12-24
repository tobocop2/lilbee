"""Tests for the licence gate of the engine pack release (tools/check_pack_licences.py)."""

from __future__ import annotations

import importlib.util
import json
import re
import stat
import zipfile
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
import yaml

from lilbee.catalog import runnable
from lilbee.providers.fleet import host_caps
from lilbee.providers.fleet.engines.base import EngineName
from lilbee.providers.fleet.engines.choice import ADAPTERS
from lilbee.providers.fleet.host_caps import HostCaps, HostOS
from tests._pack_workflow import pack_cells, pack_workflow

_SCRIPT = Path(__file__).resolve().parents[1] / "tools" / "check_pack_licences.py"


def _load() -> ModuleType:
    spec = importlib.util.spec_from_file_location("check_pack_licences", _SCRIPT)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


cpl = _load()

_IK_VERSION = ADAPTERS[EngineName.IK_LLAMA].pin_record()["version"]
_LLAMA_VERSION = ADAPTERS[EngineName.LLAMA].pin_record()["version"]
_LINUX = "py3-none-manylinux_2_34_x86_64.whl"
_WINDOWS = "py3-none-win_amd64.whl"
_LIBRARIES = {
    (EngineName.LLAMA, HostOS.LINUX): ["ggml-base"],
    (EngineName.LLAMA, HostOS.MACOS): ["ggml-base"],
    (EngineName.LLAMA, HostOS.WINDOWS): ["ggml-base"],
    (EngineName.OVMS, HostOS.LINUX): ["openvino", "ovms_shared"],
    (EngineName.OVMS, HostOS.MACOS): ["openvino", "ovms_shared"],
    (EngineName.OVMS, HostOS.WINDOWS): ["openvino"],
    (EngineName.LEMONADE, HostOS.LINUX): ["drm_amdgpu"],
}


def _host(system: str, machine: str) -> HostCaps:
    return host_caps.collect(system=system, machine=machine, cpu_info={}, nvidia=None)


def _wheel(
    folder: Path,
    name: str,
    *,
    licence: str = "MIT",
    extras: tuple[tuple[str, str], ...] = (),
    tool: str = "llama-server",
) -> Path:
    """A wheel named *name* whose package holds an executable *tool*."""
    path = folder / name
    package = name.split("-", 1)[0]
    with zipfile.ZipFile(path, "w") as archive:
        server = zipfile.ZipInfo(f"{package}/bin/{tool}")
        server.external_attr = (stat.S_IFREG | 0o755) << 16
        archive.writestr(server, "#!/bin/sh\n")
        archive.writestr(f"{package}-1.dist-info/METADATA", f"License-Expression: {licence}\n")
        for entry, text in extras:
            archive.writestr(entry, text)
    return path


def _ik(folder: Path, **kwargs: Any) -> Path:
    name = f"lilbee_engine_ik_llama_cpp-{_IK_VERSION}-4.cpu-{_LINUX}"
    return _wheel(folder, name, **kwargs)


def _plan(tmp_path: Path, plan: dict[str, list[dict[str, Any]]]) -> Path:
    path = tmp_path / "plan.json"
    path.write_text(json.dumps(plan), encoding="utf-8")
    return path


def test_every_declared_term_that_the_install_permits_passes() -> None:
    plan = {
        "llama": [
            {"cell": "linux-cpu", "license": "MIT"},
            {"cell": "linux-cuda", "license": "MIT AND LicenseRef-NVIDIA-CUDA-EULA"},
        ],
        "tei": [],
    }
    assert cpl.refused_terms(plan) == []


def test_a_gpl_term_is_refused_and_the_line_names_the_cell_and_the_terms() -> None:
    plan = {"ik": [{"cell": "linux-cpu", "license": "MIT AND GPL-3.0-only"}]}
    (line,) = cpl.refused_terms(plan)
    assert line.startswith("ik cell linux-cpu: ")
    assert "'MIT AND GPL-3.0-only'" in line


def test_an_empty_licence_is_refused() -> None:
    assert len(cpl.refused_terms({"llama": [{"cell": "c", "license": ""}]})) == 1


def test_a_cell_that_declares_no_licence_is_left_to_the_wheel_check() -> None:
    assert cpl.refused_terms({"mistralrs": [{"cell": "mistralrs-linux-x86_64-cpu"}]}) == []


def test_the_screen_runs_with_every_notice_present() -> None:
    assert {rule.file for rule in cpl.NOTICE_RULES.values()} == cpl.EVERY_NOTICE
    assert cpl.EVERY_NOTICE


def test_every_licence_that_the_cells_file_declares_passes_the_screen() -> None:
    engines = ("llama", "mistralrs", "tei", "ik", "ovms")
    plan = {engine: pack_cells(engine) for engine in engines}
    assert any("license" in cell for cells in plan.values() for cell in cells)
    assert cpl.refused_terms(plan) == []


def test_a_wheel_that_the_install_accepts_passes(tmp_path: Path) -> None:
    _ik(tmp_path)
    assert cpl.refused_wheels(tmp_path) == []


def test_the_lock_comes_from_the_shipped_adapter(tmp_path: Path) -> None:
    lock = cpl.wheel_lock(_ik(tmp_path))
    pin = ADAPTERS[EngineName.IK_LLAMA].pin_record()
    assert (lock.engine, lock.version, lock.tool) == (
        EngineName.IK_LLAMA.value,
        _IK_VERSION,
        pin["tool"],
    )
    assert lock.backend == "cpu"


def test_a_cuda_backend_with_a_dash_names_the_lock(tmp_path: Path) -> None:
    name = f"lilbee_engine_ik_llama_cpp-{_IK_VERSION}-3.cuda_sm80-{_LINUX}"
    assert cpl.wheel_lock(tmp_path / name).backend == "cuda-sm80"


def test_a_wheel_with_a_gpl_file_is_refused_by_name(tmp_path: Path) -> None:
    wheel = _ik(tmp_path, extras=(("lilbee_engine_ik_llama_cpp/COPYING.GPL", "text"),))
    (line,) = cpl.refused_wheels(tmp_path)
    assert line.startswith(f"{wheel.name}: ")
    assert "GPL, AGPL or LGPL file" in line


def test_a_wheel_that_declares_a_gpl_expression_is_refused(tmp_path: Path) -> None:
    _ik(tmp_path, licence="GPL-3.0-only")
    (line,) = cpl.refused_wheels(tmp_path)
    assert "'GPL-3.0-only'" in line


def test_a_wheel_without_a_library_that_the_adapter_names_is_refused(tmp_path: Path) -> None:
    libraries = ADAPTERS[EngineName.LLAMA].pin_record()["libraries"]
    assert libraries
    name = f"lilbee_engine_llama_cpp-{_LLAMA_VERSION}-3.cpu-{_LINUX}"
    bare, full = tmp_path / "bare", tmp_path / "full"
    bare.mkdir()
    full.mkdir()
    _wheel(bare, name)
    (line,) = cpl.refused_wheels(bare)
    assert f"has no library file for {libraries[0]!r}" in line
    package = name.split("-", 1)[0]
    entries = tuple((f"{package}/lib/lib{library}.so", "x") for library in libraries)
    _wheel(full, name, extras=entries)
    assert cpl.refused_wheels(full) == []


@pytest.mark.parametrize(
    ("project", "engine"),
    [("mistral_rs", EngineName.MISTRAL), ("tei", EngineName.TEI)],
)
def test_a_wheel_of_an_engine_without_llama_server_passes_with_its_own_tool(
    tmp_path: Path, project: str, engine: EngineName
) -> None:
    pin = ADAPTERS[engine].pin_record()
    assert pin["tool"] != "llama-server"
    _wheel(tmp_path, f"lilbee_engine_{project}-{pin['version']}-1.cpu-{_LINUX}", tool=pin["tool"])
    assert cpl.refused_wheels(tmp_path) == []


def test_a_bad_wheel_after_a_good_one_in_the_folder_is_refused(tmp_path: Path) -> None:
    _wheel(tmp_path, f"lilbee_engine_ik_llama_cpp-{_IK_VERSION}-4.cpu-{_LINUX}")
    bad = _wheel(
        tmp_path, f"lilbee_engine_ik_llama_cpp-{_IK_VERSION}-5.cpu-{_LINUX}", licence="GPL-3.0-only"
    )
    assert sorted(tmp_path.glob(cpl.WHEEL_GLOB))[-1] == bad
    (line,) = cpl.refused_wheels(tmp_path)
    assert line.startswith(f"{bad.name}: ")


def test_the_version_of_the_lock_is_the_version_of_the_wheel_name(tmp_path: Path) -> None:
    """A pack of a new upstream version passes before lilbee pins that version."""
    name = f"lilbee_engine_ik_llama_cpp-0+git000000000000-4.cpu-{_LINUX}"
    _wheel(tmp_path, name)
    assert cpl.wheel_lock(tmp_path / name).version == "0+git000000000000"
    assert cpl.refused_wheels(tmp_path) == []


def test_a_wheel_of_an_engine_with_no_shipped_adapter_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(cpl, "shipped_adapter", lambda _name: None)
    _ik(tmp_path)
    (line,) = cpl.refused_wheels(tmp_path)
    assert "lilbee ships no adapter for the engine ik_llama.cpp" in line


def test_a_wheel_name_of_no_engine_project_is_refused(tmp_path: Path) -> None:
    _wheel(tmp_path, f"lilbee_engine_nothing-1-1.cpu-{_LINUX}")
    (line,) = cpl.refused_wheels(tmp_path)
    assert "is not an engine project" in line


def test_a_folder_without_a_wheel_is_refused(tmp_path: Path) -> None:
    (tmp_path / "x.whl.sha256").write_text("x", encoding="utf-8")
    assert cpl.refused_wheels(tmp_path) == [f"{tmp_path}: no lilbee_engine_*.whl file to check."]


def test_main_terms_exits_1_and_prints_an_error_line(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    plan = _plan(tmp_path, {"ik": [{"cell": "linux-cpu", "license": "GPL-3.0-only"}]})
    assert cpl.main(["terms", str(plan)]) == 1
    out, err = capsys.readouterr()
    assert err.startswith("::error::ik cell linux-cpu: ")
    assert out == ""


def test_main_terms_exits_0_when_every_cell_passes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    plan = _plan(tmp_path, {"ik": [{"cell": "linux-cpu", "license": "MIT"}]})
    assert cpl.main(["terms", str(plan)]) == 0
    assert "lilbee accepts every pack" in capsys.readouterr().out


def test_main_wheels_checks_the_folder(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    _ik(tmp_path)
    assert cpl.main(["wheels", str(tmp_path)]) == 0
    assert "lilbee accepts every pack" in capsys.readouterr().out
    _ik(tmp_path, licence="AGPL-3.0-only")
    assert cpl.main(["wheels", str(tmp_path)]) == 1
    out, err = capsys.readouterr()
    assert "'AGPL-3.0-only'" in err
    assert out == ""


@pytest.mark.parametrize("host_os", list(HostOS))
@pytest.mark.parametrize("name", list(ADAPTERS))
def test_each_engine_names_the_libraries_of_its_wheel_for_each_platform(
    name: EngineName, host_os: HostOS
) -> None:
    assert list(ADAPTERS[name].pack_libraries(host_os)) == _LIBRARIES.get((name, host_os), [])


@pytest.mark.parametrize("host", [_host("Linux", "x86_64"), _host("Windows", "AMD64")])
@pytest.mark.parametrize("name", [EngineName.LLAMA, EngineName.OVMS])
def test_the_pin_of_an_engine_lists_what_the_engine_answers_for_the_os_of_the_host(
    monkeypatch: pytest.MonkeyPatch, name: EngineName, host: HostCaps
) -> None:
    asked: list[HostOS | None] = []

    def answer(self: object, host_os: HostOS | None) -> tuple[str, ...]:
        asked.append(host_os)
        return ("libs-of-the-answer",)

    monkeypatch.setattr(runnable, "session_host", lambda: host)
    monkeypatch.setattr(type(ADAPTERS[name]), "pack_libraries", answer)
    assert list(ADAPTERS[name].pin_record()["libraries"]) == ["libs-of-the-answer"]
    assert asked == [host.os]


def test_an_unknown_platform_gets_the_libraries_of_the_default_pack() -> None:
    assert list(ADAPTERS[EngineName.OVMS].pack_libraries(None)) == ["openvino", "ovms_shared"]


@pytest.mark.parametrize("runner", [_host("Linux", "x86_64"), _host("Windows", "AMD64")])
def test_the_lock_of_a_wheel_lists_the_libraries_of_the_wheel_platform_not_the_runner(
    monkeypatch: pytest.MonkeyPatch, runner: HostCaps
) -> None:
    monkeypatch.setattr(runnable, "session_host", lambda: runner)
    version = ADAPTERS[EngineName.OVMS].pin_record()["version"]
    linux = cpl.wheel_lock(Path(f"lilbee_engine_ovms-{version}-1.openvino-{_LINUX}"))
    windows = cpl.wheel_lock(Path(f"lilbee_engine_ovms-{version}-1.openvino-{_WINDOWS}"))
    assert linux.libraries == ("openvino", "ovms_shared")
    assert windows.libraries == ("openvino",)


def test_a_windows_ovms_wheel_passes_the_check_on_a_linux_runner(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(runnable, "session_host", lambda: _host("Linux", "x86_64"))
    version = ADAPTERS[EngineName.OVMS].pin_record()["version"]
    name = f"lilbee_engine_ovms-{version}-1.openvino-{_WINDOWS}"
    package = name.split("-", 1)[0]
    _wheel(tmp_path, name, tool="ovms.exe", extras=((f"{package}/bin/openvino.dll", "x"),))
    assert cpl.refused_wheels(tmp_path) == []


def test_main_needs_a_check() -> None:
    with pytest.raises(SystemExit):
        cpl.main([])


_CALL = re.compile(r"tools/check_pack_licences\.py (\w+) (\S+)")


def test_the_pack_workflow_calls_each_check_of_this_tool() -> None:
    workflow = yaml.safe_load(pack_workflow().read_text(encoding="utf-8"))
    calls = {
        job: [m.groups() for s in spec["steps"] for m in _CALL.finditer(s.get("run", ""))]
        for job, spec in workflow["jobs"].items()
    }
    assert calls["plan"] == [("terms", "plan.json")]
    assert calls["publish"] == [("archives", "packs")]
