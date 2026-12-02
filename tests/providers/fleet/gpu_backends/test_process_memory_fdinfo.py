"""Tests for the per-process GPU memory reader (DRM fdinfo arm)."""

from __future__ import annotations

from pathlib import Path

import pytest

from lilbee.providers.fleet.devices import MIB
from lilbee.providers.fleet.gpu_backends.process_memory import (
    _PROC,
    HeldMemory,
    MemorySource,
    fdinfo_held_memory,
)

GIB = 1024 * MIB
CARD_A = "0000:03:00.0"
CARD_B = "0000:04:00.0"
LOGGER = "lilbee.providers.fleet.gpu_backends.process_memory"


def _fdinfo(driver: str, client_id: int | None, pdev: str | None, memory: list[str]) -> str:
    lines = ["pos:\t0", "flags:\t02000002", f"drm-driver:\t{driver}"]
    if client_id is not None:
        lines.append(f"drm-client-id:\t{client_id}")
    if pdev is not None:
        lines.append(f"drm-pdev:\t{pdev}")
    lines.append("drm-engine-render:\t123 ns")
    lines.extend(memory)
    return "\n".join(lines) + "\n"


def _write(proc: Path, pid: int, fd: int, text: str) -> None:
    folder = proc / str(pid) / "fdinfo"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / str(fd)).write_text(text, encoding="utf-8")


def _vram(memory: list[str], pdev: str | None = CARD_A, client_id: int | None = 7) -> str:
    return _fdinfo("amdgpu", client_id, pdev, memory)


AMD = _vram(
    ["drm-memory-vram:\t2097152 KiB", "drm-memory-gtt: \t1024 KiB", "drm-memory-cpu: \t0 KiB"]
)
AMD_BOTH_NAMES = _vram(
    [
        "drm-resident-vram:\t1048576 KiB",
        "drm-memory-vram:\t2097152 KiB",
        "drm-resident-gtt:\t64 KiB",
    ]
)
XE = _fdinfo(
    "xe",
    9,
    CARD_B,
    [
        "drm-total-vram0:\t900 MiB",
        "drm-resident-vram0:\t512 MiB",
        "drm-resident-system:\t8 MiB",
        "drm-resident-gtt:\t4 MiB",
    ],
)
I915_LOCAL = _fdinfo(
    "i915", 4, CARD_B, ["drm-resident-local0:\t256 MiB", "drm-total-local0:\t300 MiB"]
)
I915_SYSTEM_ONLY = _fdinfo("i915", 3, "0000:00:02.0", ["drm-resident-system:\t300 MiB"])


def test_amdgpu_kib_in_the_old_name_counts_and_host_regions_do_not(tmp_path: Path) -> None:
    _write(tmp_path, 100, 5, AMD)
    assert fdinfo_held_memory({100}, tmp_path) == HeldMemory(
        {CARD_A: 2 * GIB}, MemorySource.DRM_FDINFO
    )


def test_the_source_prints_as_drm_fdinfo(tmp_path: Path) -> None:
    _write(tmp_path, 100, 5, AMD)
    held = fdinfo_held_memory({100}, tmp_path)
    assert held is not None
    assert str(held.source) == "drm-fdinfo"


def test_a_duplicated_descriptor_counts_once(tmp_path: Path) -> None:
    _write(tmp_path, 100, 5, AMD)
    _write(tmp_path, 100, 6, AMD)
    held = fdinfo_held_memory({100}, tmp_path)
    assert held is not None
    assert held.bytes_by_pci == {CARD_A: 2 * GIB}


def test_a_descriptor_inherited_by_a_second_pid_counts_once(tmp_path: Path) -> None:
    _write(tmp_path, 100, 5, AMD)
    _write(tmp_path, 101, 5, AMD)
    held = fdinfo_held_memory({100, 101}, tmp_path)
    assert held is not None
    assert held.bytes_by_pci == {CARD_A: 2 * GIB}


def test_a_pid_listed_twice_counts_once(tmp_path: Path) -> None:
    _write(tmp_path, 100, 5, AMD)
    assert fdinfo_held_memory([100, 100], tmp_path) == fdinfo_held_memory({100}, tmp_path)


def test_two_clients_on_one_card_add(tmp_path: Path) -> None:
    _write(tmp_path, 100, 5, _vram(["drm-memory-vram:\t1 KiB"], client_id=7))
    _write(tmp_path, 101, 5, _vram(["drm-memory-vram:\t2 KiB"], client_id=8))
    held = fdinfo_held_memory({100, 101}, tmp_path)
    assert held is not None
    assert held.bytes_by_pci == {CARD_A: 3 * 1024}


def test_one_client_id_on_two_cards_is_two_clients(tmp_path: Path) -> None:
    _write(tmp_path, 100, 5, _vram(["drm-memory-vram:\t1 KiB"], pdev=CARD_A, client_id=7))
    _write(tmp_path, 101, 5, _vram(["drm-memory-vram:\t2 KiB"], pdev=CARD_B, client_id=7))
    held = fdinfo_held_memory({100, 101}, tmp_path)
    assert held is not None
    assert held.bytes_by_pci == {CARD_A: 1024, CARD_B: 2048}


def test_a_client_without_an_id_counts_once_per_descriptor(tmp_path: Path) -> None:
    text = _vram(["drm-memory-vram:\t1024 KiB"], client_id=None)
    _write(tmp_path, 100, 5, text)
    _write(tmp_path, 100, 6, text)
    held = fdinfo_held_memory({100}, tmp_path)
    assert held is not None
    assert held.bytes_by_pci == {CARD_A: 2 * MIB}


def test_a_client_without_an_id_counts_once_per_process(tmp_path: Path) -> None:
    text = _vram(["drm-memory-vram:\t1024 KiB"], client_id=None)
    _write(tmp_path, 100, 5, text)
    _write(tmp_path, 101, 5, text)
    held = fdinfo_held_memory({100, 101}, tmp_path)
    assert held is not None
    assert held.bytes_by_pci == {CARD_A: 2 * MIB}


def test_resident_wins_over_the_old_name(tmp_path: Path) -> None:
    _write(tmp_path, 100, 5, AMD_BOTH_NAMES)
    held = fdinfo_held_memory({100}, tmp_path)
    assert held is not None
    assert held.bytes_by_pci == {CARD_A: GIB}


def test_xe_counts_resident_vram_and_not_the_total_or_host_regions(tmp_path: Path) -> None:
    _write(tmp_path, 100, 5, XE)
    held = fdinfo_held_memory({100}, tmp_path)
    assert held is not None
    assert held.bytes_by_pci == {CARD_B: 512 * MIB}


def test_regions_of_one_client_add(tmp_path: Path) -> None:
    text = _fdinfo(
        "xe", 9, CARD_B, ["drm-resident-vram0:\t512 MiB", "drm-resident-vram1:\t256 MiB"]
    )
    _write(tmp_path, 100, 5, text)
    held = fdinfo_held_memory({100}, tmp_path)
    assert held is not None
    assert held.bytes_by_pci == {CARD_B: 768 * MIB}


def test_a_discrete_i915_card_counts_its_local_region(tmp_path: Path) -> None:
    _write(tmp_path, 100, 5, I915_LOCAL)
    held = fdinfo_held_memory({100}, tmp_path)
    assert held is not None
    assert held.bytes_by_pci == {CARD_B: 256 * MIB}


def test_i915_stolen_local_memory_counts_with_the_local_region(tmp_path: Path) -> None:
    text = _fdinfo(
        "i915", 4, CARD_B, ["drm-resident-local0:\t256 MiB", "drm-resident-stolen-local0:\t16 MiB"]
    )
    _write(tmp_path, 100, 5, text)
    held = fdinfo_held_memory({100}, tmp_path)
    assert held is not None
    assert held.bytes_by_pci == {CARD_B: 272 * MIB}


def test_i915_stolen_local_memory_alone_is_a_reading(tmp_path: Path) -> None:
    text = _fdinfo("i915", 4, CARD_B, ["drm-resident-stolen-local0:\t16 MiB"])
    _write(tmp_path, 100, 5, text)
    held = fdinfo_held_memory({100}, tmp_path)
    assert held is not None
    assert held.bytes_by_pci == {CARD_B: 16 * MIB}


def test_a_region_of_an_unknown_name_is_logged_and_not_counted(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    text = _fdinfo(
        "xe", 9, CARD_B, ["drm-resident-vram0:\t512 MiB", "drm-resident-mystery0:\t64 MiB"]
    )
    _write(tmp_path, 100, 5, text)
    with caplog.at_level("DEBUG", logger=LOGGER):
        held = fdinfo_held_memory({100}, tmp_path)
    assert held is not None
    assert held.bytes_by_pci == {CARD_B: 512 * MIB}
    assert [r.getMessage() for r in caplog.records] == [
        "Ignored DRM memory region mystery0 of a client"
    ]


def test_the_known_host_regions_are_not_logged(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    _write(tmp_path, 100, 5, XE)
    _write(tmp_path, 100, 6, I915_SYSTEM_ONLY)
    _write(tmp_path, 100, 7, AMD)
    host = _fdinfo(
        "i915",
        5,
        CARD_B,
        [
            "drm-resident-local0:\t1 MiB",
            "drm-resident-system0:\t1 MiB",
            "drm-resident-stolen-system0:\t1 MiB",
        ],
    )
    _write(tmp_path, 100, 8, host)
    with caplog.at_level("DEBUG", logger=LOGGER):
        fdinfo_held_memory({100}, tmp_path)
    assert caplog.records == []


def test_xe_stolen_memory_of_a_discrete_card_counts_with_its_vram(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    text = _fdinfo(
        "xe",
        9,
        CARD_B,
        [
            "drm-resident-system:\t8 MiB",
            "drm-resident-vram0:\t512 MiB",
            "drm-resident-stolen:\t16 MiB",
        ],
    )
    _write(tmp_path, 100, 5, text)
    with caplog.at_level("DEBUG", logger=LOGGER):
        held = fdinfo_held_memory({100}, tmp_path)
    assert held is not None
    assert held.bytes_by_pci == {CARD_B: 528 * MIB}
    assert caplog.records == []


def test_xe_stolen_memory_of_an_igpu_is_host_memory(tmp_path: Path) -> None:
    text = _fdinfo(
        "xe",
        9,
        "0000:00:02.0",
        ["drm-resident-system:\t8 MiB", "drm-resident-stolen:\t16 MiB"],
    )
    _write(tmp_path, 100, 5, text)
    assert fdinfo_held_memory({100}, tmp_path) is None


def test_an_igpu_with_only_system_memory_gives_no_value(tmp_path: Path) -> None:
    _write(tmp_path, 100, 5, I915_SYSTEM_ONLY)
    assert fdinfo_held_memory({100}, tmp_path) is None


def test_two_cards_stay_apart(tmp_path: Path) -> None:
    _write(tmp_path, 100, 5, AMD)
    _write(tmp_path, 100, 6, XE)
    held = fdinfo_held_memory({100}, tmp_path)
    assert held is not None
    assert held.bytes_by_pci == {CARD_A: 2 * GIB, CARD_B: 512 * MIB}


def test_a_pid_outside_the_set_is_ignored(tmp_path: Path) -> None:
    _write(tmp_path, 100, 5, AMD)
    _write(tmp_path, 200, 5, XE)
    held = fdinfo_held_memory({100}, tmp_path)
    assert held is not None
    assert held.bytes_by_pci == {CARD_A: 2 * GIB}


@pytest.mark.parametrize(
    ("amount", "size"),
    [
        ("1048576", 1048576),
        ("4 KiB", 4096),
        ("4KiB", 4096),
        ("3 MiB", 3 * MIB),
        ("2 GiB", 2 * GIB),
        ("0 KiB", 0),
    ],
)
def test_a_size_is_read_with_its_unit_or_as_bytes(tmp_path: Path, amount: str, size: int) -> None:
    _write(tmp_path, 100, 5, _vram([f"drm-resident-vram:\t{amount}"]))
    assert fdinfo_held_memory({100}, tmp_path) == HeldMemory(
        {CARD_A: size}, MemorySource.DRM_FDINFO
    )


@pytest.mark.parametrize(
    "line",
    [
        "drm-resident-vram:\t",
        "drm-resident-vram:\tmany",
        "drm-resident-vram:\t12 TiB",
        "drm-resident-vram:\t12 KiB extra",
        "drm-resident-vram:\t-5 KiB",
        "drm-resident-vram:\t" + chr(0xB2),
        "drm-resident-vram:\t" + chr(0x665) + " KiB",
        "drm-resident-vram",
    ],
)
def test_a_size_that_does_not_parse_gives_no_value_and_no_error(tmp_path: Path, line: str) -> None:
    _write(tmp_path, 100, 5, _vram([line]))
    assert fdinfo_held_memory({100}, tmp_path) is None


@pytest.mark.parametrize(
    "line",
    [
        "drm-total-vram0:\t900 MiB",
        "drm-shared-vram0:\t900 MiB",
        "drm-resident-vramx:\t900 MiB",
        "drm-resident-vram0-peak:\t900 MiB",
        "x-drm-resident-vram:\t900 MiB",
        "drm-resident-system:\t900 MiB",
        "drm-memory-stolen:\t900 KiB",
    ],
)
def test_a_line_that_is_not_a_device_region_is_ignored(tmp_path: Path, line: str) -> None:
    _write(tmp_path, 100, 5, _vram([line]))
    assert fdinfo_held_memory({100}, tmp_path) is None


def test_a_client_without_a_pdev_gives_no_value(tmp_path: Path) -> None:
    _write(tmp_path, 100, 5, _vram(["drm-resident-vram:\t1 KiB"], pdev=None))
    assert fdinfo_held_memory({100}, tmp_path) is None


def test_a_pdev_that_is_not_a_pci_address_gives_no_value(tmp_path: Path) -> None:
    _write(tmp_path, 100, 5, _vram(["drm-resident-vram:\t1 KiB"], pdev="platform-gpu"))
    assert fdinfo_held_memory({100}, tmp_path) is None


def test_a_pdev_is_read_in_the_kernel_form_of_the_nvidia_reader(tmp_path: Path) -> None:
    _write(tmp_path, 100, 5, _vram(["drm-resident-vram:\t1 KiB"], pdev="0000:0A:00.0"))
    held = fdinfo_held_memory({100}, tmp_path)
    assert held is not None
    assert held.bytes_by_pci == {"0000:0a:00.0": 1024}


def test_a_reading_of_zero_is_a_reading(tmp_path: Path) -> None:
    _write(tmp_path, 100, 5, _vram(["drm-resident-vram:\t0 KiB"]))
    assert fdinfo_held_memory({100}, tmp_path) == HeldMemory({CARD_A: 0}, MemorySource.DRM_FDINFO)


def test_a_file_that_is_not_a_drm_client_is_ignored(tmp_path: Path) -> None:
    _write(tmp_path, 100, 3, "pos:\t0\nflags:\t02000002\nmnt_id:\t15\n")
    assert fdinfo_held_memory({100}, tmp_path) is None


def test_no_pids_give_no_value(tmp_path: Path) -> None:
    _write(tmp_path, 100, 5, AMD)
    assert fdinfo_held_memory(set(), tmp_path) is None


def test_a_pid_with_no_fdinfo_gives_no_value(tmp_path: Path) -> None:
    (tmp_path / "100").mkdir()
    assert fdinfo_held_memory({100}, tmp_path) is None


def test_a_missing_proc_gives_no_value(tmp_path: Path) -> None:
    assert fdinfo_held_memory({100}, tmp_path / "absent") is None


def test_an_unreadable_entry_does_not_hide_the_next_one(tmp_path: Path) -> None:
    (tmp_path / "100" / "fdinfo" / "3").mkdir(parents=True)
    _write(tmp_path, 100, 5, AMD)
    held = fdinfo_held_memory({100}, tmp_path)
    assert held is not None
    assert held.bytes_by_pci == {CARD_A: 2 * GIB}


def test_a_pid_with_no_fdinfo_does_not_hide_the_next_pid(tmp_path: Path) -> None:
    (tmp_path / "99").mkdir()
    _write(tmp_path, 100, 5, AMD)
    held = fdinfo_held_memory([99, 100], tmp_path)
    assert held is not None
    assert held.bytes_by_pci == {CARD_A: 2 * GIB}


def test_a_file_with_a_byte_that_is_not_utf8_does_not_stop_the_read(tmp_path: Path) -> None:
    folder = tmp_path / "100" / "fdinfo"
    folder.mkdir(parents=True)
    text = _vram(["drm-memory-vram:\t1 KiB"], client_id=1)
    (folder / "3").write_bytes(text.encode() + b"drm-client-name:\t\xff\n")
    _write(tmp_path, 100, 4, _vram(["drm-memory-vram:\t2 KiB"], client_id=2))
    held = fdinfo_held_memory({100}, tmp_path)
    assert held is not None
    assert held.bytes_by_pci == {CARD_A: 3 * 1024}


@pytest.mark.parametrize("error", [PermissionError, NotADirectoryError, FileNotFoundError])
def test_a_pid_whose_fdinfo_cannot_be_listed_gives_no_value(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, error: type[OSError]
) -> None:
    _write(tmp_path, 100, 5, AMD)

    def _refuse(self: Path) -> None:
        raise error("refused")

    monkeypatch.setattr(Path, "iterdir", _refuse)
    assert fdinfo_held_memory({100}, tmp_path) is None


def test_the_default_root_is_the_system_proc() -> None:
    assert Path("/proc") == _PROC


def test_a_skipped_client_does_not_hide_the_ones_after_it(tmp_path: Path) -> None:
    _write(tmp_path, 100, 3, I915_SYSTEM_ONLY)
    _write(tmp_path, 100, 4, AMD)
    _write(tmp_path, 100, 5, AMD)
    _write(tmp_path, 100, 6, XE)
    held = fdinfo_held_memory({100}, tmp_path)
    assert held is not None
    assert held.bytes_by_pci == {CARD_A: 2 * GIB, CARD_B: 512 * MIB}
