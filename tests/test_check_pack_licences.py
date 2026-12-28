"""Tests for the licence gate of the engine pack release (tools/check_pack_licences.py)."""

from __future__ import annotations

import errno
import gzip
import hashlib
import importlib.util
import json
import re
import sys
import tarfile
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from lilbee.catalog import runnable
from lilbee.providers.fleet import engine_archive, host_caps
from lilbee.providers.fleet.engine_store import (
    ChecksumError,
    EngineStore,
    LicenceRefusedError,
    MissingPackError,
    PinLock,
    PlatformAsset,
    UnsafeArchiveError,
    _name_fault,
)
from lilbee.providers.fleet.engines.base import EngineName
from lilbee.providers.fleet.engines.choice import ADAPTERS
from lilbee.providers.fleet.host_caps import HostCaps, HostOS
from tests._archives import Kind, Member, program, write_archive
from tests._pack_cells import pack_cells

_SCRIPT = Path(__file__).resolve().parents[1] / "tools" / "check_pack_licences.py"


def _load(name: str, path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


# The script imports its sibling by name, as it does when it runs from tools/.
if "pack_manifest" not in sys.modules:
    _load("pack_manifest", _SCRIPT.with_name("pack_manifest.py"))
cpl = _load("check_pack_licences", _SCRIPT)

_IK_VERSION = ADAPTERS[EngineName.IK_LLAMA].pin_record()["version"]
_LLAMA_VERSION = ADAPTERS[EngineName.LLAMA].pin_record()["version"]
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


def _pack(
    folder: Path,
    engine: str,
    *,
    version: str | None = None,
    build: int = 1,
    backend: str = "cpu",
    platform: str = "linux-x86_64",
    licence: str = "MIT",
    extras: tuple[tuple[str, str], ...] = (),
    tool: str = "llama-server",
) -> Path:
    """A pack of *engine* with an executable *tool*, named as a pack release names it."""
    stated = version or ADAPTERS[EngineName(engine)].pin_record()["version"]
    windows = platform.startswith("windows")
    suffix = "zip" if windows else "tar.gz"
    path = folder / f"{engine}-{stated}-{build}-{platform}-{backend}.{suffix}"
    document = {
        "schema": 1,
        "engine": engine,
        "version": stated,
        "build": build,
        "platform": platform,
        "min_os": None if windows else "2.34",
        "backend": backend,
        "license": licence,
    }
    members = [program(f"bin/{tool}"), Member("pack.json", json.dumps(document))]
    write_archive(path, [*members, *(Member(name, text) for name, text in extras)])
    return path


def _ik(folder: Path, **kwargs: Any) -> Path:
    return _pack(folder, "ik_llama.cpp", **kwargs)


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


def test_a_cell_that_declares_no_licence_is_left_to_the_archive_check() -> None:
    assert cpl.refused_terms({"mistralrs": [{"cell": "mistralrs-linux-x86_64-cpu"}]}) == []


def test_the_screen_runs_with_every_notice_present() -> None:
    assert {rule.file for rule in cpl.NOTICE_RULES.values()} == cpl.EVERY_NOTICE
    assert cpl.EVERY_NOTICE


def test_every_licence_that_the_cells_file_declares_passes_the_screen() -> None:
    engines = ("llama", "mistralrs", "tei", "ik", "ovms")
    plan = {engine: pack_cells(engine) for engine in engines}
    assert any("license" in cell for cells in plan.values() for cell in cells)
    assert cpl.refused_terms(plan) == []


def test_a_pack_that_the_install_accepts_passes(tmp_path: Path) -> None:
    _ik(tmp_path)
    assert cpl.refused_archives(tmp_path) == []


def test_the_lock_comes_from_the_shipped_adapter(tmp_path: Path) -> None:
    lock = cpl.archive_lock(_ik(tmp_path))
    pin = ADAPTERS[EngineName.IK_LLAMA].pin_record()
    assert (lock.engine, lock.version, lock.tool) == (
        EngineName.IK_LLAMA.value,
        _IK_VERSION,
        pin["tool"],
    )
    assert lock.backend == "cpu"


def test_the_backend_of_the_pack_json_names_the_lock(tmp_path: Path) -> None:
    assert cpl.archive_lock(_ik(tmp_path, backend="cuda-sm80")).backend == "cuda-sm80"


def test_a_pack_with_a_gpl_file_is_refused_by_name(tmp_path: Path) -> None:
    pack = _ik(tmp_path, extras=(("lib/COPYING.GPL", "text"),))
    (line,) = cpl.refused_archives(tmp_path)
    assert line.startswith(f"{pack.name}: ")
    assert "GPL, AGPL or LGPL file" in line


def test_a_pack_that_declares_a_gpl_expression_is_refused(tmp_path: Path) -> None:
    _ik(tmp_path, licence="GPL-3.0-only")
    (line,) = cpl.refused_archives(tmp_path)
    assert "'GPL-3.0-only'" in line


def test_a_pack_without_a_library_that_the_adapter_names_is_refused(tmp_path: Path) -> None:
    libraries = ADAPTERS[EngineName.LLAMA].pin_record()["libraries"]
    assert libraries
    bare, full = tmp_path / "bare", tmp_path / "full"
    bare.mkdir()
    full.mkdir()
    _pack(bare, "llama.cpp", version=_LLAMA_VERSION)
    (line,) = cpl.refused_archives(bare)
    assert f"has no library file for {libraries[0]!r}" in line
    entries = tuple((f"lib/lib{library}.so", "x") for library in libraries)
    _pack(full, "llama.cpp", version=_LLAMA_VERSION, extras=entries)
    assert cpl.refused_archives(full) == []


@pytest.mark.parametrize("engine", [EngineName.MISTRAL, EngineName.TEI])
def test_a_pack_of_an_engine_without_llama_server_passes_with_its_own_tool(
    tmp_path: Path, engine: EngineName
) -> None:
    pin = ADAPTERS[engine].pin_record()
    assert pin["tool"] != "llama-server"
    _pack(tmp_path, engine.value, tool=pin["tool"])
    assert cpl.refused_archives(tmp_path) == []


def test_a_bad_pack_after_a_good_one_in_the_folder_is_refused(tmp_path: Path) -> None:
    _ik(tmp_path, build=4)
    bad = _ik(tmp_path, build=5, licence="GPL-3.0-only")
    (line,) = cpl.refused_archives(tmp_path)
    assert line.startswith(f"{bad.name}: ")


def test_the_version_of_the_lock_is_the_version_of_the_pack_json(tmp_path: Path) -> None:
    """A pack of a new upstream version passes before lilbee pins that version."""
    pack = _ik(tmp_path, version="0+git000000000000")
    assert cpl.archive_lock(pack).version == "0+git000000000000"
    assert cpl.refused_archives(tmp_path) == []


def test_a_pack_of_an_engine_with_no_shipped_adapter_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(cpl, "shipped_adapter", lambda _name: None)
    _ik(tmp_path)
    (line,) = cpl.refused_archives(tmp_path)
    assert "lilbee ships no adapter for the engine ik_llama.cpp" in line


@pytest.mark.parametrize(
    ("members", "reason"),
    [
        ([program("bin/server")], "the pack holds no pack.json."),
        ([Member("pack.json", kind=Kind.DIRECTORY)], "the pack holds no pack.json."),
        ([Member("pack.json", '{"schema": 1, "engine": "nothing"}')], "pack.json is not valid: "),
        ([Member("pack.json", "{")], "pack.json is not valid: "),
    ],
    ids=["none", "not-a-file", "unknown-engine", "not-json"],
)
def test_a_pack_without_a_usable_pack_json_is_refused(
    tmp_path: Path, members: list[Member], reason: str
) -> None:
    write_archive(tmp_path / "x.tar.gz", members)
    (line,) = cpl.refused_archives(tmp_path)
    assert line.startswith(f"x.tar.gz: {reason}")


def test_a_file_that_is_no_archive_is_refused(tmp_path: Path) -> None:
    (tmp_path / "x.zip").write_bytes(b"nothing")
    (line,) = cpl.refused_archives(tmp_path)
    assert line.startswith("x.zip: could not be checked: ")


def test_a_folder_without_an_archive_is_refused(tmp_path: Path) -> None:
    (tmp_path / "x.tar.gz.sha256").write_text("x", encoding="utf-8")
    assert cpl.refused_archives(tmp_path) == [f"{tmp_path}: no .tar.gz or .zip file to check."]


def test_a_missing_folder_is_refused(tmp_path: Path) -> None:
    folder = tmp_path / "gone"
    assert cpl.refused_archives(folder) == [f"{folder}: no .tar.gz or .zip file to check."]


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


def test_main_archives_checks_the_folder(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _ik(tmp_path)
    assert cpl.main(["archives", str(tmp_path)]) == 0
    assert "lilbee accepts every pack" in capsys.readouterr().out
    _ik(tmp_path, licence="AGPL-3.0-only")
    assert cpl.main(["archives", str(tmp_path)]) == 1
    out, err = capsys.readouterr()
    assert "'AGPL-3.0-only'" in err
    assert out == ""


@pytest.mark.parametrize("host_os", list(HostOS))
@pytest.mark.parametrize("name", list(ADAPTERS))
def test_each_engine_names_the_libraries_of_its_pack_for_each_platform(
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
def test_the_lock_of_a_pack_lists_the_libraries_of_the_pack_platform_not_the_runner(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, runner: HostCaps
) -> None:
    monkeypatch.setattr(runnable, "session_host", lambda: runner)
    linux = cpl.archive_lock(_pack(tmp_path, "ovms", backend="openvino"))
    windows = cpl.archive_lock(
        _pack(tmp_path, "ovms", backend="openvino", platform="windows-x86_64")
    )
    assert linux.libraries == ("openvino", "ovms_shared")
    assert windows.libraries == ("openvino",)


def test_a_windows_ovms_pack_passes_the_check_on_a_linux_runner(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(runnable, "session_host", lambda: _host("Linux", "x86_64"))
    _pack(
        tmp_path,
        "ovms",
        backend="openvino",
        platform="windows-x86_64",
        tool="ovms.exe",
        extras=(("bin/openvino.dll", "x"),),
    )
    assert cpl.refused_archives(tmp_path) == []


def test_main_needs_a_check() -> None:
    with pytest.raises(SystemExit):
        cpl.main([])


# ---------------------------------------------- one check for the release and the install

_ENGINES_ROOT = "engines"
_SERVERS = {"linux-x86_64": "bin/llama-server", "windows-x86_64": "bin/llama-server.exe"}
_BOTH = tuple(_SERVERS)
_ZIP_ONLY = ("windows-x86_64",)
_DATA = b"PAYLOAD-OF-THE-MEMBER"
_DATA_NAME = "share/data.bin"


def _release_name(platform: str) -> str:
    suffix = "zip" if platform.startswith("windows") else "tar.gz"
    return f"ik_llama.cpp-{_IK_VERSION}-1-{platform}-cpu.{suffix}"


def _wrong_crc(data: bytes) -> bytes:
    assert data.count(_DATA) == 1
    return data.replace(_DATA, _DATA.lower())


def _headers_disagree(data: bytes) -> bytes:
    """Change the name in the local header only."""
    return data.replace(_DATA_NAME.encode(), b"share/other.bi", 1)


def _encrypted(data: bytes) -> bytes:
    """Set the encryption flag of the data member in its local and its central header."""
    changed = bytearray(data)
    local = data.index(_DATA_NAME.encode()) - 30
    central = data.rindex(_DATA_NAME.encode()) - 46
    assert data[local : local + 4] == b"PK\x03\x04"
    assert data[central : central + 4] == b"PK\x01\x02"
    changed[local + 6] |= 1
    changed[central + 8] |= 1
    return bytes(changed)


def _undecodable(data: bytes) -> bytes:
    """Make a name that the zip marks as UTF-8 into bytes that are not UTF-8."""
    return data.replace("\u00e9".encode(), b"\xff\xff")


def _cut(data: bytes) -> bytes:
    return data[: len(data) // 2]


def _wrong_gzip_checksum(data: bytes) -> bytes:
    """End the stream after the last member, with a checksum that does not match."""
    tar = gzip.decompress(data).rstrip(b"\0")
    packed = gzip.compress(tar + bytes(-len(tar) % tarfile.BLOCKSIZE))
    return packed[:-8] + bytes([packed[-8] ^ 1]) + packed[-7:]


@dataclass(frozen=True)
class _Bad:
    """One archive that both checks refuse, with a part of the refusal."""

    title: str
    refusal: str
    names: tuple[str, ...] = ()
    stated: Mapping[str, object] = field(default_factory=dict)
    document: str | None = None
    damage: Callable[[bytes], bytes] | None = None
    platforms: tuple[str, ...] = _BOTH


def _build(folder: Path, platform: str, case: _Bad) -> Path:
    """The archive of *case* for *platform*, under its release file name."""
    folder.mkdir(parents=True, exist_ok=True)
    stated: dict[str, object] = {
        "schema": 1,
        "engine": "ik_llama.cpp",
        "version": _IK_VERSION,
        "build": 1,
        "platform": platform,
        "min_os": None if platform.startswith("windows") else "2.34",
        "backend": "cpu",
        "license": "MIT",
    }
    stated.update(case.stated)
    document = json.dumps(stated) if case.document is None else case.document
    members = [program(_SERVERS[platform]), Member("pack.json", document)]
    members += [Member(name, _DATA if name == _DATA_NAME else b"x") for name in case.names]
    path = folder / _release_name(platform)
    write_archive(path, members)
    if case.damage is not None:
        path.write_bytes(case.damage(path.read_bytes()))
    return path


def _pin_of(path: Path) -> PinLock:
    """The pin whose release asset is *path*."""
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    asset = PlatformAsset(f"https://example.invalid/batch/{path.name}", sha, 1, None)
    cells = {"cell": asset}
    return PinLock("ik_llama.cpp", _IK_VERSION, "cpu", cells, ("MIT",), sha, "llama-server")


_BAD = [
    _Bad("cut", "is damaged|could not be checked", damage=_cut),
    _Bad(
        "gzip checksum",
        "is damaged|could not be checked",
        damage=_wrong_gzip_checksum,
        platforms=("linux-x86_64",),
    ),
    _Bad(
        "headers disagree",
        "is damaged",
        (_DATA_NAME,),
        damage=_headers_disagree,
        platforms=_ZIP_ONLY,
    ),
    _Bad("wrong CRC", "is damaged", (_DATA_NAME,), damage=_wrong_crc, platforms=_ZIP_ONLY),
    _Bad("encrypted", "is damaged", (_DATA_NAME,), damage=_encrypted, platforms=_ZIP_ONLY),
    _Bad(
        "undecodable name",
        "is damaged|could not be checked",
        ("share/\u00e9",),
        damage=_undecodable,
        platforms=_ZIP_ONLY,
    ),
    _Bad("file then folder", "cannot both exist", ("share/a", "share/a/b")),
    _Bad("folder then file", "cannot both exist", ("share/a/b", "share/a")),
    _Bad("top file then folder", "cannot both exist", ("lib", "lib/a")),
    _Bad("top folder then file", "cannot both exist", ("lib/a", "lib")),
    _Bad("top file and folder by case", "cannot both exist", ("LIB", "lib/a")),
    _Bad("top folder and file by case", "cannot both exist", ("lib/a", "LIB")),
    _Bad("case", "cannot both exist", ("share/a", "share/A")),
    _Bad("file and folder by case", "cannot both exist", ("share/LIB", "share/lib/a")),
    _Bad("folder and file by case", "cannot both exist", ("share/lib/a", "share/LIB")),
    _Bad("Windows rewrite", "cannot both exist", ("share/ab:c", "share/ab_c")),
    _Bad("last dot", "cannot both exist", ("share/a", "share/a.")),
    _Bad("last space", "cannot both exist", ("share/a", "share/a ")),
    _Bad("Unicode forms", "cannot both exist", ("share/caf\u00e9", "share/cafe\u0301")),
    _Bad("long name", "longer than 255 bytes", ("share/" + "n" * 256,)),
    _Bad("long name in bytes", "longer than 255 bytes", ("share/" + "\u00e9" * 128,)),
    _Bad("dots only", "Windows cannot use", ("share/.../a",)),
    _Bad("below the record", "for its own file", ("ENGINE-RECORD.json/a",)),
    _Bad("below the record by case", "for its own file", ("engine-record.JSON/a",)),
    _Bad("below the in-use file", "for its own file", (".in-use/a",)),
    _Bad("deep pack.json", "not JSON|not valid", document="[" * 200_000 + "]" * 200_000),
    _Bad("other engine", "does not describe", stated={"engine": "llama.cpp"}),
    _Bad("other version", "does not describe", stated={"version": "0+gitffffffffffff"}),
    _Bad("other build", "does not describe", stated={"build": 5}),
    _Bad("other platform", "does not describe", stated={"platform": "macos-arm64"}),
    _Bad("other backend", "does not describe", stated={"backend": "cuda"}),
    _Bad("no version", "does not describe|not valid", stated={"version": None}),
]
_BAD_PER_PLATFORM = [(case, platform) for case in _BAD for platform in case.platforms]


@pytest.mark.parametrize(
    ("case", "platform"),
    _BAD_PER_PLATFORM,
    ids=[f"{case.title}-{platform}" for case, platform in _BAD_PER_PLATFORM],
)
def test_the_install_and_the_release_check_refuse_the_same_pack(
    tmp_path: Path, case: _Bad, platform: str
) -> None:
    path = _build(tmp_path / "release", platform, case)
    store = EngineStore(tmp_path / _ENGINES_ROOT)
    with pytest.raises((UnsafeArchiveError, LicenceRefusedError), match=case.refusal):
        store.install_from_archive(_pin_of(path), path)
    assert store.installed() == []
    assert list(store.root.glob("ik_llama.cpp/*")) == []
    (line,) = cpl.refused_archives(path.parent)
    assert re.search(case.refusal, line)


@pytest.mark.skipif(sys.platform == "win32", reason="a POSIX name holds any byte")
def test_a_name_that_is_not_text_is_refused_by_both(tmp_path: Path) -> None:
    case = _Bad("bytes", "not valid text", ("share/\udcff",))
    path = _build(tmp_path / "release", "linux-x86_64", case)
    with pytest.raises(UnsafeArchiveError, match=case.refusal):
        EngineStore(tmp_path / _ENGINES_ROOT).install_from_archive(_pin_of(path), path)
    (line,) = cpl.refused_archives(path.parent)
    assert case.refusal in line


def test_a_name_that_is_not_text_is_named_in_the_fault() -> None:
    assert _name_fault("share/\udcff") == "holds 'share/\\udcff', a name that is not valid text"


@pytest.mark.parametrize(
    "names",
    [("share/" + "n" * 255,), ("share/ab:c",), ("Share/a", "share/b"), ("ENGINE-RECORD.json",)],
)
def test_the_install_and_the_release_check_accept_the_same_pack(
    tmp_path: Path, names: tuple[str, ...]
) -> None:
    path = _build(tmp_path / "release", "linux-x86_64", _Bad("good", "", names))
    store = EngineStore(tmp_path / _ENGINES_ROOT)
    store.install_from_archive(_pin_of(path), path)
    assert [build.version for build in store.installed()] == [_IK_VERSION]
    assert cpl.refused_archives(path.parent) == []


def test_a_full_disk_refuses_the_pack_and_does_not_call_it_unreadable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = _build(tmp_path / "release", "linux-x86_64", _Bad("good", ""))

    def unpack(_archive: Path, _dest: Path) -> None:
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(engine_archive, "unpack", unpack)
    (line,) = cpl.refused_archives(path.parent)
    assert line == (
        f"{path.name}: could not be checked: [Errno {errno.ENOSPC}] No space left on device"
    )


def test_the_install_refuses_a_licence_that_differs_from_the_pin(tmp_path: Path) -> None:
    case = _Bad("licence", "", stated={"license": "Apache-2.0"})
    path = _build(tmp_path / "release", "linux-x86_64", case)
    store = EngineStore(tmp_path / _ENGINES_ROOT)
    listed = re.escape("'Apache-2.0', but lilbee lists 'MIT'")
    with pytest.raises(LicenceRefusedError, match=listed):
        store.install_from_archive(_pin_of(path), path)
    assert store.installed() == []
    # The release writes the pack list from this pack.json, so it has no other licence.
    assert cpl.refused_archives(path.parent) == []


def test_the_release_check_unpacks_one_pack_at_a_time_and_removes_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for platform in _SERVERS:
        _build(tmp_path / "release", platform, _Bad("good", ""))
    folders: list[Path] = []
    real_unpack = engine_archive.unpack

    def unpack(archive: Path, dest: Path) -> None:
        assert not any(folder.exists() for folder in folders)
        folders.append(dest)
        real_unpack(archive, dest)
        assert (dest / "pack.json").is_file()

    monkeypatch.setattr(engine_archive, "unpack", unpack)
    assert cpl.refused_archives(tmp_path / "release") == []
    assert len(folders) == len(_SERVERS)
    assert not any(folder.exists() for folder in folders)


def test_a_hand_copied_pack_keeps_its_release_name(tmp_path: Path) -> None:
    path = _build(tmp_path / "release", "linux-x86_64", _Bad("good", ""))
    store = EngineStore(tmp_path / _ENGINES_ROOT)
    lock = _pin_of(path)
    assert store.pack_path(lock).name == path.name

    def fetch(_lock: PinLock, _held: Path) -> Path:
        raise OSError("no network")

    with pytest.raises(MissingPackError, match=re.escape(f"Copy {path.name} into")):
        store.ensure(lock, fetch)
    store.pack_path(lock).parent.mkdir(parents=True, exist_ok=True)
    store.pack_path(lock).write_bytes(path.read_bytes())
    store.ensure(lock, fetch)
    assert [build.version for build in store.installed()] == [_IK_VERSION]


def test_a_pack_that_does_not_match_its_pin_names_the_packs_releases(tmp_path: Path) -> None:
    path = _build(tmp_path / "release", "linux-x86_64", _Bad("good", ""))
    lock = replace(_pin_of(path), sha256="0" * 64)
    want = "again from https://github.com/tobocop2/lilbee-engine-packs/releases and run"
    with pytest.raises(ChecksumError, match=re.escape(want)):
        EngineStore(tmp_path / _ENGINES_ROOT).install_from_archive(lock, path)
