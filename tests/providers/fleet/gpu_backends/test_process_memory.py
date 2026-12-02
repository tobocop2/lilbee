"""Tests for the per-process GPU memory reader (NVIDIA arm)."""

from __future__ import annotations

import pytest

from lilbee.providers.fleet.devices import MIB
from lilbee.providers.fleet.gpu_backends import process_memory as pm
from lilbee.providers.fleet.gpu_backends.process_memory import (
    HeldMemory,
    MemorySource,
    held_memory,
    parse_compute_apps,
    probe_compute_apps,
)

CARD_A = "0000:03:00.0"
CARD_B = "0000:04:00.0"
SMI = (
    "1234, 00000000:03:00.0, 4096\n"
    "1234, 00000000:04:00.0, 512\n"
    "5678, 00000000:03:00.0, 1024\n"
    "9999, 00000000:03:00.0, [N/A]\n"
    "8888, 00000000:04:00.0, [Not Supported]\n"
)


def test_parse_drops_na_rows_and_keeps_two_cards_apart() -> None:
    assert parse_compute_apps(SMI) == {
        1234: {CARD_A: 4096 * MIB, CARD_B: 512 * MIB},
        5678: {CARD_A: 1024 * MIB},
    }


def test_parse_never_reads_na_as_zero() -> None:
    assert parse_compute_apps("1234, 00000000:03:00.0, [N/A]\n") == {}


def test_parse_normalises_domain_and_case() -> None:
    assert parse_compute_apps("77, 00000000:0A:00.0, 100\n") == {77: {"0000:0a:00.0": 100 * MIB}}


def test_parse_keeps_a_four_digit_domain() -> None:
    assert parse_compute_apps("77, 0000:0a:00.0, 100\n") == {77: {"0000:0a:00.0": 100 * MIB}}


def test_parse_adds_two_rows_of_one_pid_on_one_card() -> None:
    text = "5, 00000000:03:00.0, 10\n5, 00000000:03:00.0, 20\n"
    assert parse_compute_apps(text) == {5: {CARD_A: 30 * MIB}}


@pytest.mark.parametrize(
    "text",
    [
        "",
        "\n\n",
        "No running processes found\n",
        "x, 00000000:03:00.0, 10\n",
        "5, not-a-bus, 10\n",
        "5, 00000000:03:00.0\n",
        "5, 00000000:03:00.0, 10, 11\n",
        "5, 00000000:03:00.0, 482 MiB\n",
        "5, 00000000:03:00.0, \n",
        ", 00000000:03:00.0, 10\n",
        "12abc, 00000000:03:00.0, 10\n",
    ],
)
def test_parse_drops_a_row_that_does_not_parse(text: str) -> None:
    assert parse_compute_apps(text) == {}


def test_held_one_pid_on_two_cards() -> None:
    held = held_memory({1234}, SMI)
    assert held == HeldMemory({CARD_A: 4096 * MIB, CARD_B: 512 * MIB}, MemorySource.NVIDIA_SMI)


def test_held_adds_two_pids_on_one_card() -> None:
    held = held_memory({1234, 5678}, SMI)
    assert held is not None
    assert held.bytes_by_pci == {CARD_A: 5120 * MIB, CARD_B: 512 * MIB}


def test_held_source_prints_as_the_tool_name() -> None:
    held = held_memory({1234}, SMI)
    assert held is not None
    assert str(held.source) == "nvidia-smi"


def test_held_counts_a_repeated_pid_once() -> None:
    assert held_memory([1234, 1234], SMI) == held_memory({1234}, SMI)


@pytest.mark.parametrize(
    ("bus_id", "key"),
    [
        ("00000000:00:1E.0", "0000:00:1e.0"),
        ("00000000:03:00.1", "0000:03:00.1"),
        ("00000000:03:00.7", "0000:03:00.7"),
        ("10000:E0:06.0", "10000:e0:06.0"),
        ("0000000A:03:00.0", "000a:03:00.0"),
    ],
)
def test_parse_reads_each_form_of_bus_id(bus_id: str, key: str) -> None:
    assert parse_compute_apps(f"77, {bus_id}, 100\n") == {77: {key: 100 * MIB}}


@pytest.mark.parametrize(
    "bus_id",
    [
        "00000000:3:00.0",
        "00000000:03:0.0",
        "00000000:03:00.8",
        "00000000:03:00.0x",
        "00000000:003:00.0",
        "00000000:03:000.0",
        "00000000:03:00.10",
        "x00000000:03:00.0",
    ],
)
def test_parse_drops_a_malformed_bus_id(bus_id: str) -> None:
    assert parse_compute_apps(f"77, {bus_id}, 100\n") == {}


@pytest.mark.parametrize(
    "bad_row",
    ["5, 00000000:03:00.0", "5, 00000000:03:00.0, [N/A]", "x, 00000000:03:00.0, 10"],
)
def test_parse_keeps_the_rows_after_a_bad_row(bad_row: str) -> None:
    text = f"{bad_row}\n77, 00000000:04:00.0, 100\n"
    assert parse_compute_apps(text) == {77: {CARD_B: 100 * MIB}}


# A superscript two and an Arabic-Indic five: str.isdigit() accepts both, int() rejects the first.
@pytest.mark.parametrize("digit", [chr(0xB2), chr(0x665)])
@pytest.mark.parametrize("field", ["pid", "memory"])
def test_parse_drops_a_non_ascii_digit_without_raising(digit: str, field: str) -> None:
    pid, used = (digit, "10") if field == "pid" else ("5", digit)
    assert parse_compute_apps(f"{pid}, 00000000:03:00.0, {used}\n") == {}


def test_held_none_when_pid_not_listed() -> None:
    assert held_memory({42}, SMI) is None


def test_held_none_when_pid_only_prints_na() -> None:
    assert held_memory({9999}, SMI) is None


def test_held_none_when_no_tool_output() -> None:
    assert held_memory({1234}, None) is None


def test_held_none_for_no_pids() -> None:
    assert held_memory(set(), SMI) is None


def test_probe_returns_the_printed_rows(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[str, tuple[str, ...], float]] = []

    def fake(tool: str, args: tuple[str, ...], timeout: float) -> tuple[str, int | None]:
        calls.append((tool, tuple(args), timeout))
        return SMI, 0

    monkeypatch.setattr(pm, "run_tool", fake)
    assert probe_compute_apps() == SMI
    assert calls == [
        (
            "nvidia-smi",
            (
                "--query-compute-apps=pid,gpu_bus_id,used_memory",
                "--format=csv,noheader,nounits",
            ),
            5.0,
        )
    ]


@pytest.mark.parametrize("code", [None, 1, 9, 255])
def test_probe_is_none_when_the_tool_is_missing_or_exits_nonzero(
    monkeypatch: pytest.MonkeyPatch, code: int | None
) -> None:
    monkeypatch.setattr(pm, "run_tool", lambda *_a, **_k: (SMI, code))
    assert probe_compute_apps() is None


def test_probe_with_no_tool_installed_is_none(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("lilbee.providers.fleet.gpu_backends.base.shutil.which", lambda _t: None)
    monkeypatch.setenv("PATH", "")
    assert probe_compute_apps() is None
