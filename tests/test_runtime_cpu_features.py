"""Tests for ``lilbee.runtime.cpu_features``: whether this x86-64 CPU reports AVX2."""

from __future__ import annotations

import ctypes
import subprocess
import sys
from pathlib import Path

import pytest

from lilbee.runtime import cpu_features


@pytest.fixture
def x86_64(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cpu_features.platform, "machine", lambda: "x86_64")


def _cpuinfo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, text: str) -> None:
    path = tmp_path / "cpuinfo"
    path.write_text(text, encoding="utf-8")
    monkeypatch.setattr(cpu_features, "_PROC_CPUINFO", path)


_HASWELL = "processor\t: 0\nflags\t\t: fpu sse4_2 avx avx2 bmi2\n"
_SANDY_BRIDGE = "processor\t: 0\nflags\t\t: fpu sse4_2 avx\nbugs\t\t: avx2_shadow\n"


class TestLinux:
    def test_a_flags_line_with_avx2_reads_present(self, tmp_path, monkeypatch) -> None:
        _cpuinfo(tmp_path, monkeypatch, _HASWELL)
        assert cpu_features._linux_avx2() is True

    def test_a_flags_line_without_avx2_reads_absent(self, tmp_path, monkeypatch) -> None:
        _cpuinfo(tmp_path, monkeypatch, _SANDY_BRIDGE)
        assert cpu_features._linux_avx2() is False

    def test_a_flag_that_only_contains_avx2_reads_absent(self, tmp_path, monkeypatch) -> None:
        _cpuinfo(tmp_path, monkeypatch, "flags\t\t: fpu avx avx2_vnni_like\n")
        assert cpu_features._linux_avx2() is False

    def test_an_undecodable_byte_before_the_flags_line_is_skipped(
        self, tmp_path, monkeypatch
    ) -> None:
        path = tmp_path / "cpuinfo"
        path.write_bytes(b"model name\t: Intel\xff\nflags\t\t: fpu avx avx2\n")
        monkeypatch.setattr(cpu_features, "_PROC_CPUINFO", path)
        assert cpu_features._linux_avx2() is True

    def test_the_key_ends_at_the_first_colon(self, tmp_path, monkeypatch) -> None:
        _cpuinfo(tmp_path, monkeypatch, "flags\t\t: fpu avx avx2 vendor:x\n")
        assert cpu_features._linux_avx2() is True

    def test_no_flags_line_reads_unknown(self, tmp_path, monkeypatch) -> None:
        _cpuinfo(tmp_path, monkeypatch, "processor\t: 0\nmodel name\t: avx2 in a name\n")
        assert cpu_features._linux_avx2() is None

    def test_a_missing_file_reads_unknown(self, tmp_path, monkeypatch) -> None:
        monkeypatch.setattr(cpu_features, "_PROC_CPUINFO", tmp_path / "absent")
        assert cpu_features._linux_avx2() is None


def _sysctl(monkeypatch: pytest.MonkeyPatch, *, stdout: str = "", returncode: int = 0) -> list:
    """Fake sysctl. Like the real run, it gives text only when asked to capture and decode."""
    calls: list = []

    def run(argv, **kwargs):
        calls.append((argv, kwargs))
        captured = stdout if kwargs.get("text") is True else stdout.encode()
        out = captured if kwargs.get("capture_output") is True else None
        return subprocess.CompletedProcess(argv, returncode, stdout=out, stderr="")

    monkeypatch.setattr(cpu_features.subprocess, "run", run)
    return calls


class TestMacos:
    def test_one_reads_present(self, monkeypatch) -> None:
        calls = _sysctl(monkeypatch, stdout="1\n")
        assert cpu_features._macos_avx2() is True
        [(argv, kwargs)] = calls
        assert argv == ["/usr/sbin/sysctl", "-n", "hw.optional.avx2_0"]
        assert kwargs["timeout"] == 5
        assert kwargs["encoding"] == "utf-8"

    def test_zero_reads_absent(self, monkeypatch) -> None:
        _sysctl(monkeypatch, stdout="0\n")
        assert cpu_features._macos_avx2() is False

    @pytest.mark.parametrize(
        ("stdout", "returncode"), [("", 1), ("1\n", 1), ("0\n", 1), ("", 0), ("yes\n", 0)]
    )
    def test_an_unknown_key_or_answer_reads_unknown(self, monkeypatch, stdout, returncode) -> None:
        _sysctl(monkeypatch, stdout=stdout, returncode=returncode)
        assert cpu_features._macos_avx2() is None

    @pytest.mark.parametrize(
        "error", [OSError("no sysctl"), subprocess.TimeoutExpired("sysctl", 5)]
    )
    def test_a_failed_run_reads_unknown(self, monkeypatch, error) -> None:
        def run(*_args, **_kwargs):
            raise error

        monkeypatch.setattr(cpu_features.subprocess, "run", run)
        assert cpu_features._macos_avx2() is None


class _Kernel32:
    def __init__(self, present: set[int]) -> None:
        self._present = present

    def IsProcessorFeaturePresent(self, feature: int) -> int:
        return int(feature in self._present)


def _windows(monkeypatch: pytest.MonkeyPatch, present: set[int]) -> list[str]:
    loaded: list[str] = []

    def win_dll(name: str) -> _Kernel32:
        loaded.append(name)
        return _Kernel32(present)

    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(ctypes, "WinDLL", win_dll, raising=False)
    return loaded


class TestWindows:
    def test_the_avx2_feature_reads_present(self, monkeypatch) -> None:
        loaded = _windows(monkeypatch, {39, 40})
        assert cpu_features._windows_avx2() is True
        assert loaded == ["kernel32"]

    def test_avx_without_avx2_reads_absent(self, monkeypatch) -> None:
        _windows(monkeypatch, {39})
        assert cpu_features._windows_avx2() is False

    def test_neither_feature_reads_unknown(self, monkeypatch) -> None:
        # A Windows that predates both feature numbers answers no to each.
        _windows(monkeypatch, set())
        assert cpu_features._windows_avx2() is None

    def test_off_windows_reads_unknown(self, monkeypatch) -> None:
        def fail(_name: str) -> None:
            raise AssertionError("kernel32 must not be loaded off Windows")

        monkeypatch.setattr(sys, "platform", "linux")
        monkeypatch.setattr(ctypes, "WinDLL", fail, raising=False)
        assert cpu_features._windows_avx2() is None

    def test_a_kernel32_that_does_not_load_reads_unknown(self, monkeypatch) -> None:
        def fail(_name: str) -> None:
            raise OSError("not found")

        monkeypatch.setattr(sys, "platform", "win32")
        monkeypatch.setattr(ctypes, "WinDLL", fail, raising=False)
        assert cpu_features._windows_avx2() is None

    def test_a_platform_faked_to_windows_reads_unknown(self, monkeypatch) -> None:
        monkeypatch.setattr(sys, "platform", "win32")
        monkeypatch.delattr(ctypes, "WinDLL", raising=False)
        assert cpu_features._windows_avx2() is None


class TestAvx2Present:
    @pytest.mark.parametrize("machine", ["arm64", "aarch64", "ARM64", "i686", ""])
    def test_off_x86_64_reads_unknown_without_a_probe(self, monkeypatch, machine) -> None:
        def fail() -> bool:
            raise AssertionError("no probe runs off x86-64")

        monkeypatch.setattr(cpu_features.platform, "machine", lambda: machine)
        monkeypatch.setattr(cpu_features, "_linux_avx2", fail)
        monkeypatch.setattr(cpu_features.sys, "platform", "linux")
        assert cpu_features.avx2_present() is None

    @pytest.mark.parametrize(
        ("platform", "probe"),
        [
            ("linux", "_linux_avx2"),
            ("freebsd14", "_linux_avx2"),
            ("darwin", "_macos_avx2"),
            ("win32", "_windows_avx2"),
        ],
    )
    def test_each_os_asks_its_own_probe(self, monkeypatch, x86_64, platform, probe) -> None:
        monkeypatch.setattr(cpu_features.sys, "platform", platform)
        for name in ("_linux_avx2", "_macos_avx2", "_windows_avx2"):
            monkeypatch.setattr(cpu_features, name, lambda n=name: n == probe)
        assert cpu_features.avx2_present() is True

    def test_windows_reports_its_machine_as_amd64(self, monkeypatch) -> None:
        monkeypatch.setattr(cpu_features.platform, "machine", lambda: "AMD64")
        monkeypatch.setattr(cpu_features.sys, "platform", "win32")
        monkeypatch.setattr(cpu_features, "_windows_avx2", lambda: False)
        assert cpu_features.avx2_present() is False
