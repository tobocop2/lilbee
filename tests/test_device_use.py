"""Which device each model runs on, and whether a GPU run was expected."""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path
from typing import Any
from unittest import mock

import pytest
from typer.testing import CliRunner

from lilbee.cli.app import app
from lilbee.cli.commands import setup
from lilbee.core.config import cfg
from lilbee.core.health_warnings import WarningCode
from lilbee.providers import model_cache
from lilbee.providers.base import ProviderError
from lilbee.providers.fleet import device_use, gpu_hardware, rocm_runtime
from lilbee.providers.fleet import swap_manager as sm
from lilbee.providers.fleet.device_use import CpuCause, DeviceReport, cpu_cause
from lilbee.providers.fleet.engines import LLAMA
from lilbee.providers.fleet.engines.base import EngineName
from lilbee.providers.fleet.gpu_select import PCIVendorID
from lilbee.providers.fleet.groups import SwapGroup
from lilbee.providers.fleet.launch import InstanceLaunch
from lilbee.providers.fleet.placement_spec import PlacementSpec, RolePlacement
from lilbee.providers.fleet.readback import (
    MEMORY_FLAG,
    MIB,
    DeviceEvidence,
    DeviceUse,
    check_launch,
    engine_log_path,
    load_report_env,
    log_evidence,
    memory_evidence,
    merge_evidence,
)
from lilbee.providers.roles import RoleTarget, WorkerRole
from tests._engine_logs import enrol_launch

runner = CliRunner()

_GIB = 1024**3
_OFFLOAD_ALL = (
    "llama_prepare_model_devices: using device CUDA0 (NVIDIA GeForce RTX 3090)\n"
    "load_tensors: offloaded 29/29 layers to GPU\n"
    "load_tensors:        CUDA0 model buffer size =     0.00 MiB\n"
)
_OFFLOAD_PART = (
    "llama_prepare_model_devices: using device CUDA0 (NVIDIA GeForce RTX 3090)\n"
    "load_tensors: offloaded 12/29 layers to GPU\n"
)
_OFFLOAD_NONE = (
    "llama_prepare_model_devices: using device CUDA0 (NVIDIA GeForce RTX 3090)\n"
    "load_tensors: offloaded 0/29 layers to GPU\n"
    "llama_context:      CUDA0 compute buffer size =   120.00 MiB\n"
)


def _launch(role: WorkerRole = WorkerRole.CHAT, **fields: Any) -> InstanceLaunch:
    values: dict[str, Any] = {
        "role": role,
        "argv": ["/bin/llama-server"],
        "env_overrides": {},
        "model": "chat-model",
    }
    return InstanceLaunch(**{**values, **fields})


def _engine(backend: str, name: EngineName = EngineName.MISTRAL) -> Any:
    engine = mock.MagicMock()
    engine.name = name
    engine.pin_record.return_value = {"backend": backend}
    return engine


def _installed(monkeypatch: pytest.MonkeyPatch, *vendors: PCIVendorID) -> None:
    monkeypatch.setattr(gpu_hardware, "installed_gpu_vendor_ids", lambda: frozenset(vendors))
    monkeypatch.setattr(model_cache, "has_nvidia_gpu", lambda: PCIVendorID.NVIDIA in vendors)


class TestLogEvidence:
    def test_every_layer_offloaded_is_gpu_whatever_the_buffers_say(self) -> None:
        evidence = log_evidence(_OFFLOAD_ALL)
        assert evidence.use is DeviceUse.GPU
        assert evidence.layers == (29, 29)
        assert evidence.devices == ("CUDA0",)
        assert evidence.line.endswith("offloaded 29/29 layers to GPU")

    def test_some_layers_offloaded_is_partial(self) -> None:
        evidence = log_evidence(_OFFLOAD_PART)
        assert (evidence.use, evidence.layers) == (DeviceUse.PARTIAL, (12, 29))

    def test_no_layer_offloaded_is_cpu_even_with_a_gpu_device_and_compute_buffer(self) -> None:
        evidence = log_evidence(_OFFLOAD_NONE)
        assert (evidence.use, evidence.devices) == (DeviceUse.CPU, ())

    def test_the_last_load_of_a_log_wins(self) -> None:
        assert log_evidence(_OFFLOAD_ALL + _OFFLOAD_NONE).use is DeviceUse.CPU

    @pytest.mark.parametrize(
        ("text", "use"),
        [
            ("Layers 0-27: cuda[0] (23 GB)", DeviceUse.GPU),
            ("Layers 0-29: cpu (12 GB)", DeviceUse.CPU),
            ("Layers 0-13: cuda[0] (11 GB)\nLayers 14-29: cpu", DeviceUse.PARTIAL),
            ("Starting FlashBert model on Cuda(CudaDevice(DeviceId(1)))", DeviceUse.GPU),
            ("Starting Bert model on Cpu", DeviceUse.CPU),
            ("mlx device: Device(gpu, 0) (Apple M3 Pro)", DeviceUse.GPU),
            ("mlx device: Device(cpu, 0)", DeviceUse.CPU),
        ],
    )
    def test_the_placement_line_of_an_engine_that_counts_no_layers(
        self, text: str, use: DeviceUse
    ) -> None:
        assert log_evidence(text).use is use

    @pytest.mark.parametrize(
        ("text", "devices"),
        [
            ("Layers 0-27: cuda[0] (23 GB)", ("cuda0",)),
            ("Layers 0-13: cuda[0] (11 GB)\nLayers 14-29: cpu[0]", ("cuda0",)),
            ("mlx device: Device(gpu, 0)\nmlx device: Device(cpu, 0)", ("Metal0",)),
        ],
    )
    def test_the_placement_line_names_the_gpu_devices_only(
        self, text: str, devices: tuple[str, ...]
    ) -> None:
        assert log_evidence(text).devices == devices

    @pytest.mark.parametrize(
        "line",
        [
            "load_tensors: offloaded 29/29 layers to GPU",
            "Layers 0-27: cuda[0] (23 GB)",
            "Layers 0-29: cpu (12 GB)",
            "load_tensors:  Vulkan0 model buffer size = 90.00 MiB",
            "load_tensors:  CPU_Mapped model buffer size = 90.00 MiB",
        ],
    )
    @pytest.mark.parametrize(
        ("before", "after"), [("first\nsecond\n", "\nlast"), ("\n", ""), ("", "\n")]
    )
    def test_the_evidence_keeps_its_whole_line_and_no_other(
        self, line: str, before: str, after: str
    ) -> None:
        assert log_evidence(before + line + after).line == line

    def test_an_openvino_host_buffer_is_host_memory(self) -> None:
        text = "load_tensors: OPENVINO1_HOST model buffer size = 90.00 MiB"
        assert log_evidence(text).use is DeviceUse.CPU

    @pytest.mark.parametrize(
        ("text", "use", "devices"),
        [
            ("load_tensors:  Vulkan0 model buffer size = 90.00 MiB", DeviceUse.GPU, ("Vulkan0",)),
            ("load_tensors:  CPU_Mapped model buffer size = 90.00 MiB", DeviceUse.CPU, ()),
            ("llama_context:  CUDA0 compute buffer size = 90.00 MiB", DeviceUse.UNKNOWN, ()),
            ("load_tensors:  CUDA0 model buffer size = 0.00 MiB", DeviceUse.UNKNOWN, ()),
            ("llama_prepare_model_devices: using device CUDA0 (x)", DeviceUse.UNKNOWN, ()),
            ("", DeviceUse.UNKNOWN, ()),
        ],
    )
    def test_weight_buffers_decide_when_no_line_names_a_placement(
        self, text: str, use: DeviceUse, devices: tuple[str, ...]
    ) -> None:
        evidence = log_evidence(text)
        assert (evidence.use, evidence.devices) == (use, devices)


class TestMemoryEvidence:
    def test_weight_bytes_on_a_card_are_gpu(self) -> None:
        evidence = memory_evidence({"data": [{"name": "CUDA0", "model": 5}]})
        assert (evidence.use, evidence.devices) == (DeviceUse.GPU, ("CUDA0",))

    def test_the_evidence_line_lists_the_weight_bytes_of_each_device(self) -> None:
        payload = {"data": [{"name": "Host", "model": 5}, {"name": "CUDA0", "model": 1}]}
        assert memory_evidence(payload).line == "memory model bytes: CUDA0=1, Host=5"

    def test_weight_bytes_in_host_memory_alone_are_cpu(self) -> None:
        payload = {"data": [{"name": "Host", "model": 5}, {"name": "CUDA0", "compute": 9}]}
        assert memory_evidence(payload).use is DeviceUse.CPU

    @pytest.mark.parametrize("payload", [None, {"data": []}, {"data": [{"name": "CUDA0"}]}])
    def test_no_weight_bytes_prove_nothing(self, payload: object) -> None:
        assert memory_evidence(payload).use is DeviceUse.UNKNOWN

    def test_a_layer_count_wins_over_the_served_bytes(self) -> None:
        served = memory_evidence({"data": [{"name": "CUDA0", "model": 5}]})
        assert merge_evidence(log_evidence(_OFFLOAD_NONE), served).use is DeviceUse.CPU

    def test_served_bytes_win_over_a_log_without_layers(self) -> None:
        served = memory_evidence({"data": [{"name": "CUDA0", "model": 5}]})
        assert merge_evidence(log_evidence(""), served) == served

    def test_the_log_stands_when_nothing_is_served(self) -> None:
        logged = log_evidence("Starting Bert model on Cpu")
        assert merge_evidence(logged, memory_evidence(None)) == logged


class TestCheckLaunch:
    def test_a_cpu_run_is_named_and_not_read_as_a_changed_log_format(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        engine_log_path(tmp_path, "m").write_text(
            _OFFLOAD_NONE + "load_model: initializing slots\n", encoding="utf-8"
        )
        with caplog.at_level(logging.WARNING):
            warning = check_launch(tmp_path, "m", WorkerRole.CHAT, "chat-model", _GIB)
        assert warning is not None
        assert warning.code is WarningCode.GPU_NOT_SERVED
        assert "chat-model runs on the CPU" in warning.message
        assert warning.remedy is not None
        assert "GPU memory is not full" in warning.remedy
        assert "log format" not in caplog.text
        assert warning.line in caplog.text


class TestDeviceReport:
    @pytest.mark.parametrize(
        ("evidence", "cause", "text"),
        [
            (
                DeviceEvidence(DeviceUse.GPU, ("CUDA0",), (29, 29)),
                None,
                "on GPU (CUDA0, 29/29 layers)",
            ),
            (DeviceEvidence(DeviceUse.GPU), None, "on GPU"),
            (
                DeviceEvidence(DeviceUse.PARTIAL, ("CUDA0",), (12, 29)),
                None,
                "12 of 29 layers on GPU (CUDA0)",
            ),
            (DeviceEvidence(DeviceUse.PARTIAL), None, "partly on GPU"),
            (DeviceEvidence(DeviceUse.CPU), None, "runs on the CPU"),
            (DeviceEvidence(DeviceUse.UNKNOWN), None, "device not known"),
            (DeviceEvidence(DeviceUse.UNKNOWN), CpuCause.NO_GPU, "device not known"),
            (DeviceEvidence(DeviceUse.CPU), CpuCause.NO_GPU, "on CPU (no GPU found)"),
            (
                DeviceEvidence(DeviceUse.CPU),
                CpuCause.NO_USABLE_GPU,
                "on CPU (no GPU that this pack can use)",
            ),
            (DeviceEvidence(DeviceUse.CPU), CpuCause.GPU_LAYERS_ZERO, "on CPU (GPU layers 0)"),
            (
                DeviceEvidence(DeviceUse.UNKNOWN),
                CpuCause.PLACED_ON_CPU,
                "on CPU (placed on the CPU)",
            ),
            (DeviceEvidence(DeviceUse.UNKNOWN), CpuCause.CPU_BUILD, "on CPU"),
        ],
    )
    def test_the_words_of_a_report(
        self, evidence: DeviceEvidence, cause: CpuCause | None, text: str
    ) -> None:
        assert DeviceReport(evidence, cause).text == text

    def test_only_an_unexpected_cpu_run_misses_the_gpu(self) -> None:
        cpu = DeviceEvidence(DeviceUse.CPU)
        assert DeviceReport(cpu, None).missed_gpu
        assert not DeviceReport(cpu, CpuCause.CPU_BUILD).missed_gpu
        assert not DeviceReport(DeviceEvidence(DeviceUse.UNKNOWN), None).missed_gpu

    def test_the_payload_carries_the_evidence_and_the_cause(self) -> None:
        report = DeviceReport(DeviceEvidence(DeviceUse.GPU, ("CUDA0",), (3, 3)), None)
        assert report.to_payload() == {
            "device": "gpu",
            "labels": ["CUDA0"],
            "layers": [3, 3],
            "cpu_cause": None,
        }
        cpu = DeviceReport(DeviceEvidence(DeviceUse.CPU), CpuCause.NO_GPU).to_payload()
        assert (cpu["layers"], cpu["cpu_cause"]) == (None, "no GPU found")


class TestCpuCause:
    @pytest.fixture(autouse=True)
    def _linux(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(device_use.sys, "platform", "linux")
        monkeypatch.setattr(device_use, "is_cuda_build", lambda _b: False)
        monkeypatch.setattr(device_use, "is_rocm_build", lambda _b: False)
        monkeypatch.setattr(gpu_hardware, "undriven_gpu_vendor_ids", frozenset)
        monkeypatch.setattr(cfg, "n_gpu_layers", None)
        monkeypatch.setattr(cfg, "placement", "")

    def _llama_launch(self, tmp_path: Path, *modules: str) -> InstanceLaunch:
        for module in modules:
            (tmp_path / module).write_bytes(b"")
        return _launch(server_binary=str(tmp_path / "llama-server"))

    def test_gpu_layers_zero_asks_for_the_cpu(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(cfg, "n_gpu_layers", 0)
        assert cpu_cause(_engine("cuda"), _launch()) is CpuCause.GPU_LAYERS_ZERO

    def test_a_cpu_placement_asks_for_the_cpu(self, monkeypatch: pytest.MonkeyPatch) -> None:
        spec = PlacementSpec({WorkerRole.CHAT: RolePlacement(devices=(), target=RoleTarget.CPU)})
        monkeypatch.setattr(cfg, "placement", spec.to_json())
        _installed(monkeypatch, PCIVendorID.NVIDIA)
        assert cpu_cause(_engine("cuda"), _launch()) is CpuCause.PLACED_ON_CPU
        assert cpu_cause(_engine("cuda"), _launch(WorkerRole.EMBED)) is None

    @pytest.mark.parametrize(
        ("module", "vendor"),
        [
            ("libggml-cuda.so", PCIVendorID.NVIDIA),
            ("libggml-hip.so.0", PCIVendorID.AMD),
            ("ggml-vulkan.dll", PCIVendorID.INTEL),
        ],
    )
    def test_a_backend_module_expects_its_vendor(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, module: str, vendor: PCIVendorID
    ) -> None:
        launch = self._llama_launch(tmp_path, module)
        _installed(monkeypatch, vendor)
        assert cpu_cause(LLAMA, launch) is None
        _installed(monkeypatch)
        assert cpu_cause(LLAMA, launch) is CpuCause.NO_GPU

    def test_a_llama_build_with_no_gpu_backend_is_a_cpu_build(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        launch = self._llama_launch(tmp_path, "libggml-cpu.so", "libggml-base.so")
        _installed(monkeypatch, PCIVendorID.NVIDIA)
        assert cpu_cause(LLAMA, launch) is CpuCause.CPU_BUILD

    def test_a_linked_runtime_counts_without_a_module(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        launch = self._llama_launch(tmp_path)
        _installed(monkeypatch, PCIVendorID.AMD)
        monkeypatch.setattr(device_use, "is_rocm_build", lambda _b: True)
        assert cpu_cause(LLAMA, launch) is None
        monkeypatch.setattr(device_use, "is_rocm_build", lambda _b: False)
        monkeypatch.setattr(device_use, "is_cuda_build", lambda _b: True)
        _installed(monkeypatch, PCIVendorID.NVIDIA)
        assert cpu_cause(LLAMA, launch) is None

    @pytest.mark.parametrize(
        ("backend", "probe", "cause"),
        [
            ("cuda", True, None),
            ("cuda", False, CpuCause.NO_GPU),
            ("rocm", True, CpuCause.NO_USABLE_GPU),
        ],
    )
    def test_the_driver_probe_alone_reports_an_nvidia_card(
        self,
        monkeypatch: pytest.MonkeyPatch,
        backend: str,
        probe: bool,
        cause: CpuCause | None,
    ) -> None:
        _installed(monkeypatch)
        monkeypatch.setattr(model_cache, "has_nvidia_gpu", lambda: probe)
        assert cpu_cause(_engine(backend), _launch()) is cause

    @pytest.mark.parametrize(
        ("bound", "unbound", "cause"),
        [
            (frozenset({0x1A03}), frozenset(), CpuCause.NO_GPU),
            (frozenset(), frozenset({PCIVendorID.NVIDIA}), CpuCause.NO_USABLE_GPU),
        ],
    )
    def test_only_a_gpu_vendor_card_is_a_gpu_of_this_computer(
        self,
        monkeypatch: pytest.MonkeyPatch,
        bound: frozenset[int],
        unbound: frozenset[int],
        cause: CpuCause,
    ) -> None:
        _installed(monkeypatch)
        monkeypatch.setattr(gpu_hardware, "installed_gpu_vendor_ids", lambda: bound)
        monkeypatch.setattr(gpu_hardware, "undriven_gpu_vendor_ids", lambda: unbound)
        assert cpu_cause(_engine("cuda"), _launch()) is cause

    @pytest.mark.parametrize(
        ("machine", "cause"), [("arm64", None), ("x86_64", CpuCause.CPU_BUILD)]
    )
    def test_only_an_apple_silicon_build_expects_metal(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        machine: str,
        cause: CpuCause | None,
    ) -> None:
        monkeypatch.setattr(device_use.sys, "platform", "darwin")
        monkeypatch.setattr(device_use.platform, "machine", lambda: machine)
        _installed(monkeypatch)
        assert cpu_cause(LLAMA, self._llama_launch(tmp_path)) is cause

    @pytest.mark.parametrize(
        ("libraries", "cause"),
        [
            (["libggml-cpu.dylib"], CpuCause.CPU_BUILD),
            (["libggml-cpu-apple_m1.so"], CpuCause.CPU_BUILD),
            (["libggml-cpu.0.dylib", "libggml-base.0.dylib"], CpuCause.CPU_BUILD),
            (["libggml-cpu.dylib", "libggml-metal.dylib"], None),
            (["libggml-cpu.0.dylib", "libggml-metal.0.15.1.dylib"], None),
            (["libggml-cpufoo.dylib", "libggml-cpu.dylib.bak"], None),
        ],
    )
    def test_a_mac_bundle_with_no_metal_library_is_a_cpu_build(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        libraries: list[str],
        cause: CpuCause | None,
    ) -> None:
        monkeypatch.setattr(device_use.sys, "platform", "darwin")
        monkeypatch.setattr(device_use.platform, "machine", lambda: "arm64")
        _installed(monkeypatch)
        assert cpu_cause(LLAMA, self._llama_launch(tmp_path, *libraries)) is cause

    @pytest.mark.parametrize(
        ("backend", "vendors", "cause"),
        [
            ("cpu", (PCIVendorID.NVIDIA,), CpuCause.CPU_BUILD),
            ("cuda", (PCIVendorID.NVIDIA,), None),
            ("cuda", (PCIVendorID.AMD,), CpuCause.NO_USABLE_GPU),
            ("cuda", (), CpuCause.NO_GPU),
            ("openvino", (PCIVendorID.INTEL,), None),
            ("metal", (), None),
            ("npu", (PCIVendorID.INTEL,), CpuCause.NO_USABLE_GPU),
        ],
    )
    def test_the_build_of_another_engine_names_its_backend(
        self,
        monkeypatch: pytest.MonkeyPatch,
        backend: str,
        vendors: tuple[PCIVendorID, ...],
        cause: CpuCause | None,
    ) -> None:
        _installed(monkeypatch, *vendors)
        assert cpu_cause(_engine(backend), _launch()) is cause


class TestSwapManager:
    @pytest.fixture(autouse=True)
    def _expecting_a_gpu(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.cause: CpuCause | None = None
        monkeypatch.setattr(sm, "cpu_cause", lambda _e, _l: self.cause)

    def _manager(
        self, tmp_path: Path, launch: InstanceLaunch, log: str, engine: Any = LLAMA
    ) -> sm.SwapManager:
        manager = sm.SwapManager(tmp_path, SwapGroup.CHAT)
        manager._log_path = tmp_path / "logs" / "llama-swap-chat.log"
        (tmp_path / "logs").mkdir(exist_ok=True)
        enrol_launch(manager, launch, engine)
        path = manager._engine_logs.get(launch.model_id, manager._log_path)
        path.write_text(log, encoding="utf-8")
        return manager

    @pytest.mark.parametrize("estimate", [0, 4000 * MIB])
    def test_a_cpu_run_on_a_gpu_computer_is_a_health_warning(
        self, tmp_path: Path, estimate: int
    ) -> None:
        launch = _launch(est_vram_bytes=estimate)
        manager = self._manager(tmp_path, launch, _OFFLOAD_NONE)
        manager._check_estimates({launch.model_id})
        assert [w.code for w in manager.health_warnings()] == [WarningCode.GPU_NOT_SERVED]

    @pytest.mark.parametrize("estimate", [0, 4000 * MIB])
    def test_a_cpu_run_that_was_asked_for_warns_nothing(
        self, tmp_path: Path, estimate: int
    ) -> None:
        self.cause = CpuCause.GPU_LAYERS_ZERO
        launch = _launch(est_vram_bytes=estimate)
        manager = self._manager(tmp_path, launch, _OFFLOAD_NONE)
        manager._check_estimates({launch.model_id})
        assert manager.health_warnings() == []

    @pytest.mark.parametrize(
        ("own_log", "memory"),
        [(True, False), (False, False), (True, True)],
        ids=["own-log", "router-log", "memory"],
    )
    def test_the_warning_belongs_to_the_loaded_model_and_goes_with_it(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, own_log: bool, memory: bool
    ) -> None:
        engine = LLAMA
        if not own_log:
            engine = _engine("cuda")
            engine.writes_own_log = False
        argv = ["/bin/llama-server", *([MEMORY_FLAG] if memory else [])]
        launch = _launch(argv=argv)
        manager = self._manager(tmp_path, launch, _OFFLOAD_NONE, engine)
        monkeypatch.setattr(manager, "_memory_payload", lambda _m: None)
        manager._member_port_by_model = {launch.model_id: 5901}
        manager.claim_loaded({launch.model_id})()
        assert [w.code for w in manager.health_warnings()] == [WarningCode.GPU_NOT_SERVED]
        manager._check_estimates(set())
        assert manager.health_warnings() == []

    def test_the_cause_is_asked_about_the_engine_and_launch_that_run(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        asked = mock.MagicMock(return_value=None)
        monkeypatch.setattr(sm, "cpu_cause", asked)
        launch = _launch()
        manager = self._manager(tmp_path, launch, _OFFLOAD_NONE)
        manager._check_estimates({launch.model_id})
        asked.assert_called_with(LLAMA, launch)
        asked.reset_mock()
        manager.device_report(WorkerRole.CHAT)
        asked.assert_called_once_with(LLAMA, launch)

    def test_a_failed_memory_answer_is_not_evidence(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        response = mock.MagicMock(status_code=500)
        response.json.return_value = {"data": [{"name": "CUDA0", "model": _GIB}]}
        monkeypatch.setattr(
            sm, "_probe_client", lambda: mock.MagicMock(get=lambda *a, **k: response)
        )
        launch = _launch(argv=["/bin/llama-server", MEMORY_FLAG])
        manager = self._manager(tmp_path, launch, "")
        manager._member_port_by_model = {launch.model_id: 5901}
        assert manager.device_report(WorkerRole.CHAT).evidence.use is DeviceUse.UNKNOWN

    def test_a_gpu_run_with_no_estimate_warns_nothing(self, tmp_path: Path) -> None:
        launch = _launch()
        manager = self._manager(tmp_path, launch, _OFFLOAD_ALL)
        manager._check_estimates({launch.model_id})
        assert manager.health_warnings() == []

    def test_an_engine_with_no_log_of_its_own_is_read_from_the_router_log(
        self, tmp_path: Path
    ) -> None:
        engine = _engine("cuda")
        engine.writes_own_log = False
        launch = _launch()
        manager = self._manager(tmp_path, launch, "Layers 0-29: cpu (12 GB)\n", engine)
        assert manager._engine_logs == {}
        manager._check_estimates({launch.model_id})
        assert [w.code for w in manager.health_warnings()] == [WarningCode.GPU_NOT_SERVED]

    def test_a_router_log_cpu_run_that_was_asked_for_warns_nothing(self, tmp_path: Path) -> None:
        self.cause = CpuCause.CPU_BUILD
        engine = _engine("cpu")
        engine.writes_own_log = False
        manager = self._manager(tmp_path, _launch(), "Layers 0-29: cpu\n", engine)
        manager._check_estimates({_launch().model_id})
        assert manager.health_warnings() == []

    def test_a_router_log_of_two_members_names_no_model(self, tmp_path: Path) -> None:
        engine = _engine("cuda")
        engine.writes_own_log = False
        launch = _launch()
        manager = self._manager(tmp_path, launch, "Layers 0-29: cpu\n", engine)
        other = _launch(model="other", replica=1)
        manager._launch_by_model[other.model_id] = other
        assert manager.device_report(WorkerRole.CHAT).evidence.use is DeviceUse.UNKNOWN

    def test_a_missing_router_log_is_no_evidence(self, tmp_path: Path) -> None:
        engine = _engine("cuda")
        engine.writes_own_log = False
        manager = self._manager(tmp_path, _launch(), "", engine)
        manager._log_path.unlink()
        assert manager.device_report(WorkerRole.CHAT).evidence.use is DeviceUse.UNKNOWN

    @pytest.mark.parametrize("answers", [True, False])
    def test_a_memory_launch_reads_the_served_weights(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, answers: bool
    ) -> None:
        response = mock.MagicMock(status_code=200 if answers else 500)
        response.json.return_value = {"data": [{"name": "Host", "model": _GIB}]}
        monkeypatch.setattr(
            sm, "_probe_client", lambda: mock.MagicMock(get=lambda *a, **k: response)
        )
        launch = _launch(argv=["/bin/llama-server", MEMORY_FLAG], est_vram_bytes=_GIB)
        manager = self._manager(tmp_path, launch, "" if answers else _OFFLOAD_NONE)
        manager._member_port_by_model = {launch.model_id: 5901}
        manager._check_estimates({launch.model_id})
        assert [w.code for w in manager.health_warnings()] == [WarningCode.GPU_NOT_SERVED]
        assert manager.device_report(WorkerRole.CHAT).evidence.use is DeviceUse.CPU

    def test_a_memory_launch_with_no_port_has_no_served_answer(self, tmp_path: Path) -> None:
        launch = _launch(argv=["/bin/llama-server", MEMORY_FLAG])
        manager = self._manager(tmp_path, launch, _OFFLOAD_ALL)
        assert manager.device_report(WorkerRole.CHAT).evidence.use is DeviceUse.GPU


class TestSelfCheckCommand:
    @staticmethod
    def _run(tmp_path: Path, chat: DeviceReport, embed: DeviceReport, *extra: str) -> Any:
        model = tmp_path / "m.gguf"
        model.write_bytes(b"m")
        with (
            mock.patch.object(setup, "_self_check_chat", return_value=("Paris", chat)),
            mock.patch.object(setup, "_self_check_embed", return_value=(8, embed)),
        ):
            paths = ["--chat-model-path", str(model), "--embed-model-path", str(model)]
            return runner.invoke(app, [*extra, "self-check", *paths])

    def test_a_model_on_the_cpu_of_a_gpu_computer_fails(self, tmp_path: Path) -> None:
        gpu = DeviceReport(DeviceEvidence(DeviceUse.GPU, ("CUDA0",), (3, 3)), None)
        cpu = DeviceReport(DeviceEvidence(DeviceUse.CPU, layers=(0, 29)), None)
        result = self._run(tmp_path, gpu, cpu)
        assert result.exit_code == 1, result.output
        assert "Chat device: on GPU (CUDA0, 3/3 layers)" in result.output
        assert "Embed device: runs on the CPU" in result.output
        assert "SELF-CHECK FAILED" in result.output
        assert "PASSED" not in result.output

    def test_the_json_of_a_failure_names_each_device(self, tmp_path: Path) -> None:
        cpu = DeviceReport(DeviceEvidence(DeviceUse.CPU), None)
        result = self._run(tmp_path, cpu, cpu, "--json")
        assert result.exit_code == 1
        payload = json.loads(result.stdout.strip().splitlines()[-1])
        assert payload["ok"] is False
        assert payload["devices"]["chat"]["device"] == "cpu"
        assert "runs on the CPU" in payload["error"]

    def test_a_partial_offload_passes_with_a_warning(self, tmp_path: Path) -> None:
        part = DeviceReport(DeviceEvidence(DeviceUse.PARTIAL, ("CUDA0",), (12, 29)), None)
        result = self._run(tmp_path, part, part)
        assert result.exit_code == 0, result.output
        assert "12 of 29 layers on GPU" in result.output
        assert "Warning:" in result.output
        assert "SELF-CHECK PASSED" in result.output

    @pytest.mark.parametrize(
        ("libraries", "exit_code"),
        [
            (["libggml-cpu.dylib"], 0),
            (["libggml-cpu.dylib", "libggml-metal.dylib"], 1),
        ],
    )
    def test_on_a_mac_a_cpu_run_fails_only_for_a_build_with_metal(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        libraries: list[str],
        exit_code: int,
    ) -> None:
        monkeypatch.setattr(cfg, "n_gpu_layers", None)
        monkeypatch.setattr(cfg, "placement", "")
        bundle = tmp_path / "bin"
        bundle.mkdir()
        for library in libraries:
            (bundle / library).write_bytes(b"")
        launch = _launch(server_binary=str(bundle / "llama-server"))
        manager = TestSwapManager()._manager(tmp_path, launch, _OFFLOAD_NONE)
        # Only the report is read as on a Mac; the command runs on the real platform.
        with monkeypatch.context() as mac:
            mac.setattr(device_use.sys, "platform", "darwin")
            mac.setattr(device_use.platform, "machine", lambda: "arm64")
            report = manager.device_report(WorkerRole.CHAT)
        result = self._run(tmp_path, report, report)
        assert result.exit_code == exit_code, result.output
        if exit_code:
            assert "Chat device: runs on the CPU" in result.output
            assert "SELF-CHECK FAILED" in result.output

    def test_the_json_of_a_pass_names_each_device(self, tmp_path: Path) -> None:
        unknown = DeviceReport(DeviceEvidence(DeviceUse.UNKNOWN), None)
        result = self._run(tmp_path, unknown, unknown, "--json")
        assert result.exit_code == 0, result.output
        payload = json.loads(result.stdout.strip().splitlines()[-1])
        assert payload["devices"]["embed"]["device"] == "unknown"

    def test_the_check_launch_logs_the_load_report(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        started: list[InstanceLaunch] = []
        swap = mock.MagicMock()
        swap.start.side_effect = lambda launches, **_kw: started.extend(launches)
        monkeypatch.setattr(
            "lilbee.providers.fleet.planning.build_single_role_launch",
            lambda role, path, *, engine, model_ref: _launch(env_overrides={"A": "1"}),
        )
        monkeypatch.setattr("lilbee.providers.fleet.swap_manager.SwapManager", lambda *_a: swap)
        monkeypatch.setattr("lilbee.providers.fleet.client.LlamaServerClient", mock.MagicMock())
        monkeypatch.setattr("tempfile.mkdtemp", lambda *a, **k: str(tmp_path / "wd"))
        setup._self_check_server(WorkerRole.CHAT, tmp_path / "m.gguf")
        assert started[0].env_overrides == {"A": "1", **load_report_env()}


@pytest.mark.skipif(sys.platform != "linux", reason="the ROCm check is Linux only")
class TestRocmModuleBuild:
    def _binary(self, tmp_path: Path) -> Path:
        (tmp_path / "libggml-hip.so").write_bytes(b"")
        return tmp_path / "llama-server"

    def test_the_module_beside_the_binary_makes_it_a_rocm_build(self, tmp_path: Path) -> None:
        assert rocm_runtime.is_rocm_build(self._binary(tmp_path))

    def test_a_broken_pack_on_a_discrete_card_names_the_pack_and_the_way_out(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        binary = self._binary(tmp_path)
        monkeypatch.setattr(cfg, "n_gpu_layers", None)
        monkeypatch.setattr(rocm_runtime, "_amd_gpu_present", lambda: True)
        monkeypatch.setattr(rocm_runtime, "_amd_discrete_gpu_proven", lambda: True)
        with pytest.raises(ProviderError) as raised:
            rocm_runtime.assert_rocm_devices_usable(binary, [], "")
        assert str(binary) in str(raised.value)
        assert "n_gpu_layers to 0" in str(raised.value)

    def test_a_cpu_build_on_a_discrete_card_starts_with_no_device(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        (tmp_path / "libggml-cpu.so").write_bytes(b"")
        binary = tmp_path / "llama-server"
        binary.write_bytes(b"")
        monkeypatch.setattr(cfg, "n_gpu_layers", None)
        monkeypatch.setattr(rocm_runtime, "_amd_gpu_present", lambda: True)
        monkeypatch.setattr(rocm_runtime, "_amd_discrete_gpu_proven", lambda: True)
        rocm_runtime.assert_rocm_devices_usable(binary, [], "")

    def test_gpu_layers_zero_starts_a_broken_pack(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(cfg, "n_gpu_layers", 0)
        monkeypatch.setattr(rocm_runtime, "_amd_gpu_present", lambda: True)
        monkeypatch.setattr(rocm_runtime, "_amd_discrete_gpu_proven", lambda: True)
        rocm_runtime.assert_rocm_devices_usable(self._binary(tmp_path), [], "")


class TestAcceleratorClass:
    @pytest.mark.parametrize(
        ("class_code", "vendor", "counted"),
        [
            (0x030000, PCIVendorID.INTEL, True),
            (0x120000, PCIVendorID.AMD, True),
            (0x120000, PCIVendorID.NVIDIA, True),
            (0x120000, PCIVendorID.INTEL, False),
            (0x020000, PCIVendorID.NVIDIA, False),
        ],
    )
    def test_an_accelerator_counts_for_amd_and_nvidia(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        class_code: int,
        vendor: PCIVendorID,
        counted: bool,
    ) -> None:
        device = tmp_path / "gpu"  # Windows refuses a colon in a folder name
        device.mkdir()
        (device / "class").write_text(f"0x{class_code:06x}\n", encoding="utf-8")
        (device / "vendor").write_text(f"0x{int(vendor):04x}\n", encoding="utf-8")
        monkeypatch.setattr(gpu_hardware, "_SYSFS_PCI_DEVICE_DIR", tmp_path)
        vendors = [found.vendor_id for found in gpu_hardware._linux_display_controllers()]
        assert (vendors == [int(vendor)]) is counted
