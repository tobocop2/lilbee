"""The llama.cpp pack backend on AMD and Intel GPU hosts: rocm, vulkan, else cpu."""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import replace
from pathlib import Path

import pytest

from lilbee.app import engine_service
from lilbee.catalog import runnable
from lilbee.core.config import cfg
from lilbee.providers.fleet import binary, engine_manifest, first_use, gpu_hardware, host_caps
from lilbee.providers.fleet.engines.base import EngineName
from lilbee.providers.fleet.engines.llama import _ROCM_GFX, LlamaCppAdapter, pack_backend
from lilbee.providers.fleet.host_caps import HostCaps, collect, gfx_target
from tests._published import pack_row, render_table

AMD = 0x1002
INTEL = 0x8086
NVIDIA = 0x10DE
VERSION = "1.13614.1"
SHA = "cd" * 32
_ROOT = Path(__file__).resolve().parents[1]


def _host(
    system: str = "Linux",
    machine: str = "x86_64",
    *,
    vendors: tuple[int, ...] = (),
    gfx: tuple[str, ...] = (),
    loader: bool = False,
    numa: bool = False,
) -> HostCaps:
    return collect(
        system=system,
        machine=machine,
        cpu_info={"flags": ["avx2"]},
        nvidia=None,
        display_vendors=vendors,
        amd_gfx=gfx,
        vulkan_loader=loader,
        libnuma=numa,
    )


@pytest.mark.parametrize(
    ("host", "backend"),
    [
        pytest.param(_host(vendors=(AMD,), gfx=("gfx1100",), loader=True, numa=True), "rocm"),
        pytest.param(_host(vendors=(AMD,), gfx=("gfx1100",), loader=False, numa=True), "rocm"),
        pytest.param(_host(vendors=(AMD,), gfx=("gfx1100",), loader=True, numa=False), "vulkan"),
        pytest.param(_host(vendors=(AMD,), gfx=("gfx1010",), loader=True, numa=True), "vulkan"),
        pytest.param(_host(vendors=(AMD,), gfx=("gfx906",), loader=True, numa=True), "vulkan"),
        pytest.param(_host(vendors=(AMD,), loader=True, numa=True), "vulkan"),
        pytest.param(_host(vendors=(INTEL,), loader=True, numa=True), "vulkan"),
        pytest.param(_host(vendors=(AMD,), gfx=("gfx1100",), numa=False), "cpu"),
        pytest.param(_host(vendors=(INTEL,), loader=False), "cpu"),
        pytest.param(_host(vendors=(NVIDIA,), loader=True), "cpu"),
        pytest.param(_host(loader=True, numa=True), "cpu"),
        pytest.param(_host("Windows", "AMD64", vendors=(AMD,), loader=True), "vulkan"),
        pytest.param(_host("Windows", "AMD64", vendors=(INTEL,), loader=True), "vulkan"),
        pytest.param(
            _host("Windows", "AMD64", vendors=(AMD,), gfx=("gfx1100",), loader=True, numa=True),
            "vulkan",
        ),
        pytest.param(_host("Windows", "AMD64", vendors=(AMD,), loader=False), "cpu"),
        pytest.param(
            _host("Linux", "aarch64", vendors=(AMD,), gfx=("gfx1100",), loader=True, numa=True),
            "cpu",
        ),
        pytest.param(_host("Darwin", "arm64", vendors=(AMD,), loader=True), "metal"),
    ],
)
def test_the_backend_follows_the_gpu_and_the_host_libraries(host: HostCaps, backend: str) -> None:
    assert pack_backend(host) == backend


def _sysfs_host(
    root: Path,
    monkeypatch: pytest.MonkeyPatch,
    devices: list[tuple[str, str]],
    *,
    gfx: tuple[str, ...] = (),
    numa: bool = False,
) -> HostCaps:
    """A Linux host whose PCI devices are (class, vendor) pairs under a fake sysfs."""
    for index, (class_code, vendor) in enumerate(devices):
        device = root / f"0000-{index:02x}-00.0"
        device.mkdir()
        (device / "class").write_text(f"{class_code}\n", encoding="utf-8")
        (device / "vendor").write_text(f"{vendor}\n", encoding="utf-8")
        (device / "driver").mkdir()
    monkeypatch.setattr(gpu_hardware.sys, "platform", "linux")
    monkeypatch.setattr(gpu_hardware, "_SYSFS_PCI_DEVICE_DIR", root)
    return collect(
        system="Linux",
        machine="x86_64",
        cpu_info={},
        nvidia=None,
        display_vendors=(
            gpu_hardware.installed_gpu_vendor_ids() - gpu_hardware.compute_only_vendor_ids()
        ),
        amd_gfx=gfx,
        vulkan_loader=True,
        libnuma=numa,
    )


_INSTINCT = ("0x120000", "0x1002")
_BMC = ("0x030000", "0x1a03")


def test_an_instinct_card_beside_a_bmc_chip_gets_the_cpu_pack_without_libnuma(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """RADV does not support Instinct cards: the Vulkan pack loses the device on an MI350."""
    host = _sysfs_host(tmp_path, monkeypatch, [_BMC, _INSTINCT], gfx=("gfx950",))
    assert pack_backend(host) == "cpu"


def test_an_instinct_card_beside_a_bmc_chip_gets_the_rocm_pack_with_libnuma(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    host = _sysfs_host(tmp_path, monkeypatch, [_BMC, _INSTINCT], gfx=("gfx950",), numa=True)
    assert pack_backend(host) == "rocm"


def test_an_instinct_card_beside_a_radeon_card_gets_the_vulkan_pack(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The Radeon card is class 0x03 and keeps the pick; the Instinct card adds nothing."""
    host = _sysfs_host(tmp_path, monkeypatch, [_BMC, ("0x030000", "0x1002"), _INSTINCT])
    assert host.display_vendors == {0x1A03, AMD}
    assert pack_backend(host) == "vulkan"


def test_an_intel_npu_beside_a_bmc_chip_gets_the_cpu_pack(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    host = _sysfs_host(tmp_path, monkeypatch, [_BMC, ("0x120000", "0x8086")])
    assert pack_backend(host) == "cpu"


def test_a_host_with_only_a_bmc_chip_gets_the_cpu_pack(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    host = _sysfs_host(tmp_path, monkeypatch, [("0x030000", "0x1a03")])
    assert pack_backend(host) == "cpu"


def test_a_display_class_amd_card_still_gets_the_vulkan_pack(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    host = _sysfs_host(tmp_path, monkeypatch, [("0x030000", "0x1a03"), ("0x030200", "0x1002")])
    assert pack_backend(host) == "vulkan"


def test_a_usable_nvidia_card_wins_over_an_amd_gpu() -> None:
    facts = {"driver": "550", "cuda_driver": 12040, "gpus": [{"name": "c", "cc": [8, 6]}]}
    host = collect(
        system="Linux",
        machine="x86_64",
        cpu_info={},
        nvidia=facts,
        display_vendors=(AMD, NVIDIA),
        amd_gfx=("gfx1100",),
        vulkan_loader=True,
        libnuma=True,
    )
    assert pack_backend(host) == "cuda"


@pytest.mark.parametrize(
    ("system", "machine", "vendors", "gfx", "cell"),
    [
        ("Linux", "x86_64", (AMD,), ("gfx1100",), "linux-x86_64-rocm"),
        ("Linux", "x86_64", (INTEL,), (), "linux-x86_64-vulkan"),
        ("Windows", "AMD64", (AMD,), (), "windows-x86_64-vulkan"),
    ],
)
def test_the_pack_pin_names_the_cell_of_the_gpu_pack(
    system: str,
    machine: str,
    vendors: tuple[int, ...],
    gfx: tuple[str, ...],
    cell: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    host = _host(system, machine, vendors=vendors, gfx=gfx, loader=True, numa=True)
    monkeypatch.setattr(runnable, "session_host", lambda: host)
    monkeypatch.setattr(
        engine_manifest,
        "MANIFESTS",
        render_table([(pack_row(EngineName.LLAMA, VERSION, cell), SHA, 1)]),
    )
    pin = LlamaCppAdapter().pack_pin()
    assert pin["backend"] == cell.rsplit("-", 1)[1]
    assert pin["sha256"] == SHA
    assert list(pin["platforms"]) == [cell]


@pytest.mark.parametrize(
    ("version", "name"),
    [(110000, "gfx1100"), (90010, "gfx90a"), (100300, "gfx1030"), (90006, "gfx906")],
)
def test_the_kernel_gfx_version_becomes_the_gfx_name(version: int, name: str) -> None:
    assert gfx_target(version) == name


def test_the_gfx_targets_come_from_each_gpu_node_of_the_compute_driver(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for node, version in (("0", 0), ("1", 110000), ("2", 90010), ("3", 1)):
        folder = tmp_path / node
        folder.mkdir()
        (folder / "properties").write_text(
            f"cpu_cores_count 8\ngfx_target_version {version}\nsimd_count 0\n", encoding="utf-8"
        )
    monkeypatch.setattr(host_caps, "_SYSFS_KFD_NODES", tmp_path)
    assert host_caps._amd_gfx_targets() == ["gfx1100", "gfx90a", "gfx001"]


def test_a_host_with_no_compute_driver_reports_no_gfx_target(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(host_caps, "_SYSFS_KFD_NODES", tmp_path / "missing")
    assert host_caps._amd_gfx_targets() == []


def test_an_unreadable_compute_driver_folder_reports_no_gfx_target(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _Denied:
        def glob(self, pattern: str) -> list[Path]:
            raise PermissionError(pattern)

    monkeypatch.setattr(host_caps, "_SYSFS_KFD_NODES", _Denied())
    assert host_caps._amd_gfx_targets() == []


def test_the_live_host_reads_the_vendors_the_gfx_targets_and_the_libraries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(host_caps.platform, "system", lambda: "Linux")
    monkeypatch.setattr(host_caps.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(host_caps, "host_facts", lambda: None)
    monkeypatch.setattr(host_caps, "_cpu_info", lambda: {})
    monkeypatch.setattr(host_caps, "_accel_devices", lambda: [])
    monkeypatch.setattr(host_caps, "installed_gpu_vendor_ids", lambda: frozenset({AMD}))
    monkeypatch.setattr(host_caps, "_amd_gfx_targets", lambda: ["gfx1100"])
    asked: list[str] = []

    def _find(name: str) -> str | None:
        asked.append(name)
        return f"lib{name}.so.1"

    monkeypatch.setattr(host_caps, "find_library", _find)
    host = host_caps.detect()
    assert host.display_vendors == {AMD}
    assert host.amd_gfx == ("gfx1100",)
    assert host.vulkan_loader and host.libnuma
    assert sorted(asked) == ["numa", "vulkan"]
    assert pack_backend(host) == "rocm"


def test_the_live_windows_host_asks_for_the_windows_loader_and_not_for_numa(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(host_caps.platform, "system", lambda: "Windows")
    monkeypatch.setattr(host_caps.platform, "machine", lambda: "AMD64")
    monkeypatch.setattr(host_caps, "host_facts", lambda: None)
    monkeypatch.setattr(host_caps, "_cpu_info", lambda: {})
    monkeypatch.setattr(host_caps, "installed_gpu_vendor_ids", lambda: frozenset({INTEL}))
    # A Windows host has no compute-driver topology to read.
    monkeypatch.setattr(host_caps, "_amd_gfx_targets", lambda: ["gfx1100"])
    asked: list[str] = []
    monkeypatch.setattr(host_caps, "find_library", lambda name: asked.append(name) or "x.dll")
    host = host_caps.detect()
    assert asked == ["vulkan-1"]
    assert host.amd_gfx == ()
    assert not host.libnuma
    assert pack_backend(host) == "vulkan"


def test_a_host_read_with_no_loader_and_no_numa_library_installs_the_cpu_pack() -> None:
    host = collect(
        system="Linux",
        machine="x86_64",
        cpu_info={"flags": ["avx2"]},
        nvidia=None,
        display_vendors=(AMD,),
        amd_gfx=("gfx1100",),
    )
    assert not host.vulkan_loader
    assert not host.libnuma
    assert pack_backend(host) == "cpu"


@pytest.mark.parametrize(
    ("field", "unread"),
    [
        ("amd_gfx", ()),
        ("vulkan_loader", False),
        ("libnuma", False),
        ("display_vendors", frozenset()),
    ],
)
def test_a_host_field_that_nothing_read_reports_no_gpu_support(field: str, unread: object) -> None:
    default = HostCaps.__dataclass_fields__[field].default
    assert default == unread
    assert type(default) is type(unread)


def test_a_missing_library_is_reported_absent(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(host_caps, "find_library", lambda _name: None)
    assert host_caps._has_library("vulkan") is False


@pytest.mark.parametrize(
    ("host", "advice"),
    [
        pytest.param(
            _host(vendors=(INTEL,)),
            "For the Vulkan build, install the Vulkan loader (libvulkan1 or vulkan-loader). ",
            id="linux-x86_64",
        ),
        pytest.param(
            _host("Windows", "AMD64", vendors=(INTEL,)),
            "For the Vulkan build, install or update the GPU driver, "
            "which provides the Vulkan loader. ",
            id="windows-x86_64",
        ),
        pytest.param(_host("Linux", "aarch64", vendors=(INTEL,)), "", id="linux-arm64"),
        pytest.param(_host("Windows", "ARM64", vendors=(INTEL,)), "", id="windows-arm64"),
        pytest.param(_host("Darwin", "x86_64", vendors=(INTEL,)), "", id="macos-x86_64"),
    ],
)
def test_the_warning_for_an_unserved_gpu_matches_the_host_platform(
    host: HostCaps,
    advice: str,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setattr(runnable, "session_host", lambda: host)
    with caplog.at_level("WARNING", logger=first_use.__name__):
        first_use.warn_if_gpu_unserved()
    assert caplog.messages == [
        "This computer has an Intel GPU, and no llama.cpp pack can use it here. "
        f"lilbee installs the CPU build. {advice}To use your own build, set "
        "LILBEE_LLAMA_SERVER_PATH to your llama-server."
    ]


def test_a_host_that_gets_the_vulkan_pack_is_not_warned(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    host = _host(vendors=(INTEL,), loader=True)
    monkeypatch.setattr(runnable, "session_host", lambda: host)
    with caplog.at_level("WARNING", logger=first_use.__name__):
        first_use.warn_if_gpu_unserved()
    assert caplog.records == []


def test_the_warning_reads_the_vendors_of_the_session_host_not_a_second_reading(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    host = _host(vendors=(INTEL,))
    monkeypatch.setattr(runnable, "session_host", lambda: host)
    monkeypatch.setattr(gpu_hardware, "installed_gpu_counts", lambda: Counter({AMD: 1}))
    with caplog.at_level("WARNING", logger=first_use.__name__):
        first_use.warn_if_gpu_unserved()
    assert "an Intel GPU" in caplog.text
    assert "AMD" not in caplog.text


_NUMA_WARNING = (
    "This computer has an AMD GPU that the llama.cpp ROCm build serves, but the NUMA library "
    "(libnuma) is missing. lilbee installs the CPU build. Install it with 'sudo apt install "
    "libnuma1' (or 'sudo dnf install numactl-libs'), then run lilbee engine install llama.cpp."
)
_LOADER_ADVICE = "For the Vulkan build, install the Vulkan loader (libvulkan1 or vulkan-loader). "
_LOADER_TAIL = f" {_LOADER_ADVICE.rstrip()}"


@pytest.mark.parametrize(
    ("host", "advice"),
    [
        pytest.param(_host(vendors=(AMD,), gfx=("gfx1010",)), _LOADER_ADVICE, id="gfx-not-served"),
        pytest.param(_host(vendors=(AMD,)), _LOADER_ADVICE, id="gfx-unread"),
        pytest.param(
            _host("Linux", "aarch64", vendors=(AMD,), gfx=("gfx1100",)), "", id="arm64-rocm-card"
        ),
        pytest.param(
            _host("Windows", "AMD64", vendors=(AMD,), gfx=("gfx1100",)),
            "For the Vulkan build, install or update the GPU driver, "
            "which provides the Vulkan loader. ",
            id="windows-rocm-card",
        ),
    ],
)
def test_the_warning_for_an_amd_gpu_names_the_library_each_pack_needs(
    host: HostCaps,
    advice: str,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setattr(runnable, "session_host", lambda: host)
    with caplog.at_level("WARNING", logger=first_use.__name__):
        first_use.warn_if_gpu_unserved()
    assert caplog.messages == [
        "This computer has an AMD GPU, and no llama.cpp pack can use it here. "
        f"lilbee installs the CPU build. {advice}To use your own build, set "
        "LILBEE_LLAMA_SERVER_PATH to your llama-server."
    ]


def test_the_rocm_gfx_set_is_the_target_list_of_the_pack_build_less_gfx906() -> None:
    script = (_ROOT / "tools/wheel-build/cmake_args.sh").read_text(encoding="utf-8")
    wanted = re.search(r'^rocm_wanted_targets="([^"]+)"', script, re.MULTILINE)
    assert wanted is not None
    # The ROCm of the pack build has no GEMM kernels for gfx906, so the built wheel omits it.
    assert set(wanted[1].split()) - {"gfx906"} == _ROCM_GFX


@pytest.mark.parametrize(
    ("system", "machine", "gfx", "cell", "sha256", "size"),
    [
        (
            "Linux",
            "x86_64",
            ("gfx1100",),
            "linux-x86_64-rocm",
            "8beaa29794debe44d97f2d4a16ba83bf1727e226d48ed709a01d999881dd46d9",
            584479488,
        ),
        (
            "Linux",
            "x86_64",
            (),
            "linux-x86_64-vulkan",
            "6b25c72e075c522fe7e7ada8bda408716db56deb96cc63f2be6038090c669f08",
            21266523,
        ),
        (
            "Windows",
            "AMD64",
            (),
            "windows-x86_64-vulkan",
            "0179789d0526b181a9b8ed644b827333a77b82ebf8875cf66a10fecf5c155ea2",
            12339921,
        ),
    ],
)
def test_the_shipped_table_pins_the_published_pack_of_each_gpu_cell(
    system: str,
    machine: str,
    gfx: tuple[str, ...],
    cell: str,
    sha256: str,
    size: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    host = _host(system, machine, vendors=(AMD,), gfx=gfx, loader=True, numa=True)
    monkeypatch.setattr(runnable, "session_host", lambda: host)
    pin = LlamaCppAdapter().pack_pin()
    assert pin["sha256"] == sha256
    assert list(pin["platforms"]) == [cell]
    lock, lock_cell = first_use.pack_lock()
    assert lock_cell == cell
    # The downloader checks the byte count of the pack against this size.
    assert lock.platforms[cell].size == size
    row = engine_manifest.MANIFESTS["llama.cpp"][VERSION][cell]
    assert row["url"].startswith(
        "https://github.com/tobocop2/lilbee-engine-packs/releases/download/"
        "engine-packs-20261224-llama/"
    )
    filename = row["url"].rsplit("/", 1)[1]
    build = "6" if system == "Windows" else "4"
    suffix = "zip" if system == "Windows" else "tar.gz"
    assert filename == f"llama.cpp-{VERSION}-{build}-{cell}.{suffix}"
    assert row["min_os"] == ("2.34" if system == "Linux" else None)


@pytest.mark.parametrize(
    ("compute_only", "vendors"), [(frozenset(), {AMD}), (frozenset({AMD}), set())]
)
def test_a_compute_only_card_offers_no_vulkan_pack(
    monkeypatch: pytest.MonkeyPatch, compute_only: frozenset[int], vendors: set[int]
) -> None:
    monkeypatch.setattr(host_caps, "installed_gpu_vendor_ids", lambda: frozenset({AMD}))
    monkeypatch.setattr(host_caps, "compute_only_vendor_ids", lambda: compute_only)
    assert host_caps.detect().display_vendors == vendors


@pytest.mark.parametrize(
    ("devices", "tail"),
    [
        pytest.param([_BMC, _INSTINCT], "", id="instinct-beside-bmc"),
        pytest.param([_INSTINCT], "", id="instinct-alone"),
        pytest.param([("0x030000", "0x1002")], _LOADER_TAIL, id="radeon-without-loader"),
    ],
)
def test_a_missing_numa_library_warns_once_with_the_install_command(
    devices: list[tuple[str, str]],
    tail: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    host = _sysfs_host(tmp_path, monkeypatch, devices, gfx=("gfx950",))
    host = replace(host, vulkan_loader=False)
    monkeypatch.setattr(runnable, "session_host", lambda: host)
    with caplog.at_level("WARNING", logger=first_use.__name__):
        first_use.warn_if_gpu_unserved()
    assert caplog.messages == [_NUMA_WARNING + tail]


def test_the_engine_list_names_the_missing_numa_library(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    host = _sysfs_host(tmp_path, monkeypatch, [_BMC, _INSTINCT], gfx=("gfx950",))
    host = replace(host, vulkan_loader=False)
    monkeypatch.setattr(runnable, "session_host", lambda: host)
    assert _NUMA_WARNING in str(engine_service.engine_list().notice)


def test_the_engine_list_says_nothing_of_numa_when_a_set_server_serves(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    host = _sysfs_host(tmp_path, monkeypatch, [_INSTINCT], gfx=("gfx950",))
    monkeypatch.setattr(runnable, "session_host", lambda: host)
    server = tmp_path / "llama-server"
    server.write_text("#!/bin/sh\n", encoding="utf-8")
    monkeypatch.setattr(cfg, "llama_server_path", str(server))
    assert "libnuma" not in str(engine_service.engine_list().notice)


def test_the_engine_list_says_nothing_of_numa_under_a_set_path_that_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    host = _sysfs_host(tmp_path, monkeypatch, [_INSTINCT], gfx=("gfx950",))
    monkeypatch.setattr(runnable, "session_host", lambda: host)
    monkeypatch.setattr(cfg, "llama_server_path", str(tmp_path / "absent"))
    notice = str(engine_service.engine_list().notice)
    assert "is not a file" in notice
    assert "libnuma" not in notice


def test_the_engine_list_says_nothing_of_numa_when_the_vulkan_pack_serves(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    host = _host(vendors=(AMD,), gfx=("gfx1100",), loader=True, numa=False)
    monkeypatch.setattr(runnable, "session_host", lambda: host)
    assert "libnuma" not in str(engine_service.engine_list().notice)


def test_the_engine_list_names_numa_while_a_cpu_pack_serves(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    host = _sysfs_host(tmp_path, monkeypatch, [_INSTINCT], gfx=("gfx950",))
    monkeypatch.setattr(runnable, "session_host", lambda: host)
    server = tmp_path / "llama-server"
    server.write_text("#!/bin/sh\n", encoding="utf-8")
    monkeypatch.setattr(
        engine_service, "llama_server_source", lambda: (binary.EngineSource.PACK, server)
    )
    assert _NUMA_WARNING in str(engine_service.engine_list().notice)
