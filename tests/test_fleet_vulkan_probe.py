"""Tests for isolating the native Vulkan enumeration in a child process."""

from __future__ import annotations

import logging

import pytest

from lilbee.providers.fleet import gpu_select
from lilbee.providers.fleet.pci import PciAddress


class TestTheLoaderRunsOutOfProcess:
    """A faulting ICD must not be able to take the daemon with it.

    vkCreateInstance loads every vendor ICD on the host. A conflicting or broken
    one segfaults the caller, and no except clause in Python can catch that. The
    enumeration therefore runs in a child whose death is an answer, not a crash.
    """

    def test_a_child_that_dies_reports_no_opinion(self, monkeypatch, caplog) -> None:
        # A segfaulting ICD shows up as a negative return code, not an exception.
        monkeypatch.setattr(gpu_select, "_run_probe_child", lambda: ("", -11, "Segmentation fault"))
        with caplog.at_level(logging.DEBUG, logger="lilbee.providers.fleet.gpu_select"):
            assert gpu_select._enumerate_vulkan_devices() is None
        assert "Segmentation fault" in caplog.text

    def test_a_child_that_answers_nothing_is_a_host_with_no_adapters(self, monkeypatch) -> None:
        # Distinct from a crash: the loader ran and found none.
        monkeypatch.setattr(gpu_select, "_run_probe_child", lambda: ("[]", 0, ""))
        assert gpu_select._enumerate_vulkan_devices() == []

    def test_a_child_that_answers_is_parsed_back(self, monkeypatch) -> None:
        payload = (
            '[{"index": 0, "device_type": 2, "device_name": "RTX 4090", "vendor_id": 4318,'
            ' "vram_bytes": 100, "device_uuid": "abcd", "storage_buffer_16bit": true,'
            ' "free_bytes": 90, "pci_address": "0000:01:00.0"}]'
        )
        monkeypatch.setattr(gpu_select, "_run_probe_child", lambda: (payload, 0, ""))
        devices = gpu_select._enumerate_vulkan_devices()
        assert devices is not None
        assert [(d.index, d.device_name, d.vram_bytes) for d in devices] == [(0, "RTX 4090", 100)]
        assert (devices[0].device_type, devices[0].vendor_id) == (2, 4318)
        assert (devices[0].storage_buffer_16bit, devices[0].free_bytes) == (True, 90)
        # The UUID is bytes on this side of the boundary and travels as hex.
        assert devices[0].device_uuid == bytes.fromhex("abcd")
        # The address is a value on this side of the boundary and travels as text.
        assert devices[0].pci_address == PciAddress(0, 1, 0, 0)

    def test_an_adapter_with_no_address_is_parsed_back_with_none(self, monkeypatch) -> None:
        payload = (
            '[{"index": 0, "device_type": 2, "device_name": "gpu", "vendor_id": 4318,'
            ' "vram_bytes": 100, "device_uuid": "", "storage_buffer_16bit": null,'
            ' "free_bytes": null, "pci_address": null}]'
        )
        monkeypatch.setattr(gpu_select, "_run_probe_child", lambda: (payload, 0, ""))
        devices = gpu_select._enumerate_vulkan_devices()
        assert devices is not None
        assert devices[0].pci_address is None

    @pytest.mark.parametrize("text", ['"not an address"', '"0000:01:00.9"'])
    def test_an_address_that_is_not_one_is_no_opinion(self, monkeypatch, text) -> None:
        payload = (
            '[{"index": 0, "device_type": 2, "device_name": "gpu", "vendor_id": 4318,'
            ' "vram_bytes": 100, "device_uuid": "", "storage_buffer_16bit": null,'
            f' "free_bytes": null, "pci_address": {text}}}]'
        )
        monkeypatch.setattr(gpu_select, "_run_probe_child", lambda: (payload, 0, ""))
        assert gpu_select._enumerate_vulkan_devices() is None

    def test_a_payload_without_the_address_field_is_no_opinion(self, monkeypatch) -> None:
        payload = (
            '[{"index": 0, "device_type": 2, "device_name": "gpu", "vendor_id": 4318,'
            ' "vram_bytes": 100, "device_uuid": "", "storage_buffer_16bit": null,'
            ' "free_bytes": null}]'
        )
        monkeypatch.setattr(gpu_select, "_run_probe_child", lambda: (payload, 0, ""))
        assert gpu_select._enumerate_vulkan_devices() is None

    def test_unparseable_output_is_no_opinion(self, monkeypatch) -> None:
        monkeypatch.setattr(gpu_select, "_run_probe_child", lambda: ("not json", 0, ""))
        assert gpu_select._enumerate_vulkan_devices() is None


class TestTheChildEntryPoint:
    """The child is a plain module with a main(), like every other reinvocation."""

    def test_main_prints_the_enumeration_as_json(self, monkeypatch, capsys) -> None:
        import json

        from lilbee.providers.fleet import vulkan_probe

        monkeypatch.setattr(
            vulkan_probe,
            "enumerate_in_process",
            lambda: [
                gpu_select.VulkanDevice(
                    index=1,
                    device_type=1,
                    device_name="gpu",
                    vendor_id=4318,
                    vram_bytes=8,
                    device_uuid=b"\xab",
                    storage_buffer_16bit=True,
                    free_bytes=4,
                    pci_address=PciAddress(0, 0x0A, 0, 0),
                ),
                gpu_select.VulkanDevice(index=2, device_type=1, device_name="igpu", vendor_id=1),
            ],
        )
        vulkan_probe.main()
        printed = json.loads(capsys.readouterr().out)
        assert printed[0] == {
            "index": 1,
            "device_type": 1,
            "device_name": "gpu",
            "vendor_id": 4318,
            "vram_bytes": 8,
            "device_uuid": "ab",
            "storage_buffer_16bit": True,
            "free_bytes": 4,
            "pci_address": "0000:0a:00.0",
        }
        assert printed[1]["pci_address"] is None

    def test_main_exits_non_zero_when_the_loader_has_no_opinion(self, monkeypatch) -> None:
        import pytest

        from lilbee.providers.fleet import vulkan_probe

        monkeypatch.setattr(vulkan_probe, "enumerate_in_process", lambda: None)
        with pytest.raises(SystemExit) as excinfo:
            vulkan_probe.main()
        assert excinfo.value.code != 0


class TestACrashingChildIsContained:
    """The whole point, exercised against a real process rather than a stub."""

    def test_a_segfaulting_child_leaves_the_parent_running(self) -> None:
        import signal
        import sys

        from lilbee.providers.fleet.proc import run_bounded

        # What a faulting ICD does inside vkCreateInstance. In-process this ends
        # the daemon; through run_bounded it is a non-zero return code and a
        # parent that is still here to read it, which is the whole contract.
        _stdout, returncode = run_bounded(
            [sys.executable, "-c", "import os, signal; os.kill(os.getpid(), signal.SIGSEGV)"],
            timeout_s=10.0,
            kill_wait_s=5.0,
            label="crash-probe",
        )
        assert returncode != 0
        if sys.platform != "win32":
            # POSIX reports the signal as a negative code. Windows turns the same
            # call into TerminateProcess and reports the number positively, so the
            # exact value is not the portable part of this.
            assert returncode == -signal.SIGSEGV


class TestTheChildSpawnItself:
    """The spawn is bounded and its failures are answers, not exceptions."""

    def test_a_child_that_cannot_be_run_is_no_opinion(self, monkeypatch, caplog) -> None:
        from lilbee.providers.base import ProviderError

        def _cannot_run() -> tuple[str, int, str]:
            raise ProviderError("no interpreter")

        monkeypatch.setattr(gpu_select, "_run_probe_child", _cannot_run)
        with caplog.at_level(logging.DEBUG, logger="lilbee.providers.fleet.gpu_select"):
            assert gpu_select._enumerate_vulkan_devices() is None
        assert "could not be run" in caplog.text

    def test_a_child_that_times_out_is_no_opinion(self, monkeypatch, caplog) -> None:
        # TimeoutExpired is a SubprocessError, not an OSError; it must read as
        # a probe failure rather than escape to the caller.
        import subprocess

        def _times_out() -> tuple[str, int, str]:
            raise subprocess.TimeoutExpired(cmd="vulkan-probe", timeout=10.0)

        monkeypatch.setattr(gpu_select, "_run_probe_child", _times_out)
        with caplog.at_level(logging.DEBUG, logger="lilbee.providers.fleet.gpu_select"):
            assert gpu_select._enumerate_vulkan_devices() is None
        assert "could not be run" in caplog.text

    def test_the_spawn_is_bounded_and_names_itself(self, monkeypatch) -> None:
        # A wedged ICD can hang inside vkCreateInstance rather than fault, so the
        # read that asked must not hang with it.
        seen: dict[str, object] = {}

        def _fake_run_bounded(argv, **kwargs):
            seen["argv"] = argv
            seen.update(kwargs)
            return "[]", 0

        monkeypatch.setattr("lilbee.providers.fleet.proc.run_bounded", _fake_run_bounded)
        gpu_select._run_probe_child()
        assert seen["argv"][1:] == ["-m", "lilbee.providers.fleet.vulkan_probe"]
        assert seen["timeout_s"] > 0
        assert seen["label"] == "vulkan-probe"


def test_the_debug_log_of_a_failed_vulkan_child_hides_credentials(monkeypatch, caplog) -> None:
    stderr = "GET https://user:hunter2pass@icd.example/x\nAuthorization: Bearer abc123tokenvalue\n"
    monkeypatch.setattr(gpu_select, "_run_probe_child", lambda: ("", 1, stderr))
    with caplog.at_level(logging.DEBUG, logger="lilbee.providers.fleet.gpu_select"):
        assert gpu_select._enumerate_vulkan_devices() is None
    assert "Vulkan probe child exited 1" in caplog.text
    assert "hunter2pass" not in caplog.text
    assert "abc123tokenvalue" not in caplog.text
    assert "[redacted]" in caplog.text
