"""The device list and the device line of an OpenVINO build of llama.cpp."""

from __future__ import annotations

from itertools import pairwise
from pathlib import Path

import pytest

from lilbee.core.config import cfg
from lilbee.core.config.enums import KvCacheType
from lilbee.providers.fleet import devices as dev_mod
from lilbee.providers.fleet import planning
from lilbee.providers.fleet.devices import probe_devices
from lilbee.providers.fleet.engines.base import MemoryEstimate, MemoryRequest
from lilbee.providers.fleet.engines.llama import LLAMA
from lilbee.providers.fleet.openvino_listing import (
    is_integrated,
    parse_devices,
    planned_gpu_name,
)
from lilbee.providers.fleet.readback import (
    DeviceUse,
    log_evidence,
    logged_devices,
    memory_evidence,
    merge_evidence,
)
from lilbee.providers.roles import EngineBackend, WorkerRole
from tests._fleet_engines import GIB, Role, model_file, prepare_host

_FIXTURES = Path(__file__).parent / "conformance" / "fixtures" / "engines"
# The GET /memory rows of the CPU run of the OpenVINO pack on a Xeon host.
_CPU_RUN_MEMORY = {
    "data": [
        {"name": "OPENVINO0", "model": 633495552, "context": 234881024, "compute": 25165824},
        {"name": "Host", "model": 165306368, "context": 2430976, "compute": 6309920},
    ]
}


def _fixture(name: str) -> str:
    return (_FIXTURES / name).read_text(encoding="utf-8")


def _device_lines(name: str) -> list[str]:
    """The device lines of the list at the top of a recorded fixture."""
    lines = _fixture(name).splitlines()
    start = lines.index("Available devices:") + 1
    end = start
    while end < len(lines) and lines[end].startswith("  "):
        end += 1
    return lines[start:end]


def _probe(monkeypatch: pytest.MonkeyPatch, lines: list[str]) -> dev_mod.DeviceProbe:
    output = "\n".join(["Available devices:", *lines])
    monkeypatch.setattr(dev_mod, "_run_list_devices", lambda _binary, _timeout: (output, 0))
    monkeypatch.setattr(dev_mod, "attach_pci", lambda found: found)
    return probe_devices(Path("/bin/llama-server"))


class TestDeviceList:
    def test_the_selected_intel_gpu_counts_under_its_list_name(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        probe = _probe(monkeypatch, _device_lines("openvino-gpu.log"))
        assert [(d.backend, d.index, d.name) for d in probe.devices] == [
            ("OPENVINO", 1, "Intel(R) UHD Graphics (iGPU)")
        ]
        assert probe.backend is EngineBackend.OPENVINO
        assert probe.backend.value == "openvino"
        assert probe.devices[0].unified is True
        assert probe.devices[0].total_bytes == 14274 * 1024 * 1024

    def test_a_cpu_device_is_never_a_gpu(self, monkeypatch: pytest.MonkeyPatch) -> None:
        probe = _probe(monkeypatch, _device_lines("openvino-cpu.log"))
        assert (probe.devices, probe.backend, probe.refused_all) == ([], EngineBackend.CPU, False)

    def test_a_gpu_of_another_vendor_does_not_count(self, monkeypatch: pytest.MonkeyPatch) -> None:
        probe = _probe(monkeypatch, _device_lines("openvino-two-gpu.list-devices.log"))
        assert (probe.devices, probe.refused_all) == ([], False)

    def test_a_selected_gpu_of_another_vendor_does_not_count(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        nvidia = _device_lines("openvino-two-gpu.list-devices.log")[1]
        probe = _probe(monkeypatch, [nvidia.replace(" - ", " (selected) - ", 1)])
        assert ("NVIDIA" in nvidia, probe.devices) == (True, [])

    def test_an_intel_gpu_that_is_not_selected_does_not_count(self) -> None:
        line = _device_lines("openvino-gpu.log")[1].replace(" (selected)", "")
        assert planned_gpu_name(line) is None

    def test_a_line_of_another_backend_names_no_gpu(self) -> None:
        assert planned_gpu_name("  CUDA0: NVIDIA GeForce RTX 3090 (24268 MiB)") is None

    def test_the_list_marks_the_selected_device(self) -> None:
        listed = parse_devices(_fixture("openvino-gpu.log"))
        assert [(d.name, d.selected) for d in listed] == [("CPU", False), ("GPU", True)]

    @pytest.mark.parametrize(
        ("name", "integrated"),
        [("Intel(R) UHD Graphics (iGPU)", True), ("Intel(R) Arc(TM) A770 (dGPU)", False)],
    )
    def test_the_name_says_whether_the_memory_is_shared(self, name: str, integrated: bool) -> None:
        assert is_integrated(name) is integrated


def _chat_launch(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, lines: list[str]
) -> tuple[list[str], dict[str, str]]:
    """The counted devices and the argv values of a chat launch on a device list."""
    output = "\n".join(["Available devices:", *lines])
    monkeypatch.setattr(dev_mod, "_run_list_devices", lambda _binary, _timeout: (output, 0))
    monkeypatch.setattr(dev_mod, "attach_pci", lambda found: found)
    prepare_host(monkeypatch, tmp_path, (Role(WorkerRole.CHAT, 1),), 32 * GIB)
    binary = tmp_path / "llama-server"
    binary.write_bytes(b"")
    binary.chmod(0o755)
    monkeypatch.setattr(cfg, "llama_server_path", str(binary))
    model = tmp_path / model_file(WorkerRole.CHAT)
    argv = list(planning.build_single_role_launch(WorkerRole.CHAT, model, engine=LLAMA).argv)
    counted = [f"{d.backend}{d.index}" for d in planning.resolve_devices(LLAMA.binary(), LLAMA)]
    planning.clear_read_device_cache()
    return counted, dict(pairwise(argv))


def _chat_flags(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, fixture: str
) -> tuple[list[str], str, str | None, str | None]:
    """The devices, flash flag and cache types of a chat launch on a recorded device list."""
    counted, values = _chat_launch(monkeypatch, tmp_path, _device_lines(fixture))
    return (
        counted,
        values["--flash-attn"],
        values.get("--cache-type-k"),
        values.get("--cache-type-v"),
    )


class TestLaunchOnACountedGpu:
    """A counted OpenVINO GPU keeps the flash attention and cache type of the launch."""

    def test_flash_attention_stays_on_with_the_configured_cache_type(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        monkeypatch.setattr(cfg, "flash_attention", None)
        monkeypatch.setattr(cfg, "kv_cache_type", KvCacheType.Q8_0)
        flags = _chat_flags(monkeypatch, tmp_path, "openvino-gpu.log")
        assert flags == (["OPENVINO1"], "on", "q8_0", "q8_0")

    def test_the_cache_type_setting_reaches_the_launch(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        monkeypatch.setattr(cfg, "flash_attention", True)
        monkeypatch.setattr(cfg, "kv_cache_type", KvCacheType.Q4_0)
        flags = _chat_flags(monkeypatch, tmp_path, "openvino-gpu.log")
        assert flags == (["OPENVINO1"], "on", "q4_0", "q4_0")

    def test_flash_attention_can_still_be_turned_off(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        monkeypatch.setattr(cfg, "flash_attention", False)
        flags = _chat_flags(monkeypatch, tmp_path, "openvino-gpu.log")
        assert flags[:2] == (["OPENVINO1"], "off")

    @pytest.mark.parametrize(("kind", "charged_on_cpu"), [("(iGPU)", {True}), ("(dGPU)", {False})])
    def test_only_a_shared_memory_gpu_is_charged_as_a_cpu_load(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
        kind: str,
        charged_on_cpu: set[bool],
    ) -> None:
        charged: set[bool] = set()
        adapter = type(LLAMA)
        estimate = adapter.estimate_memory

        def record(engine: object, request: MemoryRequest) -> MemoryEstimate:
            charged.add(request.on_cpu)
            return estimate(engine, request)

        monkeypatch.setattr(adapter, "estimate_memory", record)
        lines = [line.replace("(iGPU)", kind) for line in _device_lines("openvino-gpu.log")]
        counted, _values = _chat_launch(monkeypatch, tmp_path, lines)
        assert (counted, charged) == (["OPENVINO1"], charged_on_cpu)

    @pytest.mark.parametrize(("kind", "from_system"), [("(iGPU)", True), ("(dGPU)", False)])
    def test_only_a_shared_memory_gpu_is_sized_against_system_memory(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, kind: str, from_system: bool
    ) -> None:
        lines = [line.replace("(iGPU)", kind) for line in _device_lines("openvino-gpu.log")]
        _chat_launch(monkeypatch, tmp_path, lines)
        budget = planning.plan_sizing_budget(LLAMA)
        planning.clear_read_device_cache()
        assert (budget == 32 * GIB) is from_system


class TestDeviceLine:
    def test_a_named_cpu_is_a_cpu_run_whatever_the_layer_count_says(self) -> None:
        evidence = log_evidence(_fixture("openvino-cpu.log"))
        assert (evidence.use, evidence.devices, evidence.layers) == (DeviceUse.CPU, (), None)
        assert evidence.line.endswith("OpenVINO: using device CPU")

    def test_the_served_bytes_do_not_override_a_named_cpu(self) -> None:
        served = memory_evidence(_CPU_RUN_MEMORY)
        assert served.use is DeviceUse.GPU
        merged = merge_evidence(log_evidence(_fixture("openvino-cpu.log")), served)
        assert merged.use is DeviceUse.CPU

    def test_a_gpu_run_names_the_device_once(self) -> None:
        text = _fixture("openvino-gpu.log")
        assert logged_devices(text) == ["OPENVINO1"]
        evidence = log_evidence(text)
        assert (evidence.use, evidence.devices) == (DeviceUse.GPU, ("OPENVINO1",))
