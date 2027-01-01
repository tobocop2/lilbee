"""The /memory readback path: probe, launch flag, and estimate check.

An engine carrying llama.cpp PR 26130 serves its per-device allocation on
``GET /memory`` when launched with ``--memory``. These tests cover the new
path end to end at the unit level: the ``--help`` capability probe, the flag
on the argv, the swap config leaving the trace-log env off, the response
parsing, and the swap manager routing the check to the endpoint. The log
path keeps its own tests untouched; an engine without the flag must behave
exactly as before.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import pytest

from lilbee.providers.fleet import binary as binary_mod
from lilbee.providers.fleet import readback
from lilbee.providers.fleet import swap_manager as sm
from lilbee.providers.fleet.adapters import ROLE_SPECS, build_server_argv
from lilbee.providers.fleet.engines import LLAMA
from lilbee.providers.fleet.groups import SwapGroup
from lilbee.providers.fleet.launch import InstanceLaunch
from lilbee.providers.fleet.readback import (
    MEMORY_FLAG,
    check_launch,
    check_memory_report,
    parse_memory_rows,
    supports_memory_readback,
)
from lilbee.providers.fleet.swap_config import build_swap_config
from lilbee.providers.roles import WorkerRole
from tests._engine_key import key_for
from tests._engine_logs import enrol_launch

GIB = 1024**3

# GET /memory as PR 26130's server answers it for tinygemma3 on Metal: a GPU
# row with every buffer class including the vision projector, and a host row
# without total/free.
_METAL_VISION_PAYLOAD = {
    "n_layer": 8,
    "data": [
        {
            "name": "MTL0",
            "model": 40707072,
            "context": 510656512,
            "compute": 165136416,
            "mmproj": 2181120,
            "total": 22906503168,
            "free": 22187376640,
        },
        {"name": "Host", "model": 35660288, "context": 4195328, "compute": 152064032},
    ],
}
_MTL0_TOTAL = 40707072 + 510656512 + 165136416 + 2181120


class TestParseMemoryRows:
    def test_sums_every_buffer_class_per_device(self) -> None:
        rows = parse_memory_rows(_METAL_VISION_PAYLOAD)
        assert rows["MTL0"] == _MTL0_TOTAL
        assert rows["Host"] == 35660288 + 4195328 + 152064032

    def test_a_row_without_mmproj_sums_the_rest(self) -> None:
        payload = {"data": [{"name": "CUDA0", "model": 100, "context": 20, "compute": 3}]}
        assert parse_memory_rows(payload) == {"CUDA0": 123}

    def test_malformed_payloads_parse_empty(self) -> None:
        assert parse_memory_rows({}) == {}
        assert parse_memory_rows({"data": "nope"}) == {}
        assert parse_memory_rows([]) == {}
        assert parse_memory_rows({"data": [{"model": 5}, "junk", {"name": ""}]}) == {}

    def test_non_numeric_sizes_are_ignored(self) -> None:
        payload = {"data": [{"name": "CUDA0", "model": "big", "compute": 7}]}
        assert parse_memory_rows(payload) == {"CUDA0": 7}

    def test_host_and_cpu_rows_are_host_devices(self) -> None:
        # The endpoint names host memory "Host" (and "CPU_REPACK" on a
        # CPU-only build), unlike the log's "CUDA_Host" shape; both spellings
        # must be excluded from GPU totals.
        assert readback._is_host_device("Host")
        assert readback._is_host_device("CPU_REPACK")
        assert not readback._is_host_device("MTL0")


class TestCheckMemoryReport:
    def test_quiet_when_the_report_matches_the_estimate(self, caplog) -> None:
        with caplog.at_level(logging.WARNING):
            warned = check_memory_report(
                WorkerRole.CHAT,
                "gemma",
                _MTL0_TOTAL,
                {"MTL0": _MTL0_TOTAL},
                _METAL_VISION_PAYLOAD,
            )
        assert not warned
        assert not caplog.records

    def test_mmproj_bytes_count_without_any_fudge(self, caplog) -> None:
        # The estimate charged the projector to MTL0; the report carries it in
        # the mmproj field. No est_unreported_bytes adjustment exists on this
        # path, and the check stays quiet because the row already balances.
        estimate = {"MTL0": _MTL0_TOTAL - 2181120 + 2181120}
        with caplog.at_level(logging.WARNING):
            warned = check_memory_report(
                WorkerRole.CHAT, "gemma", sum(estimate.values()), estimate, _METAL_VISION_PAYLOAD
            )
        assert not warned

    def test_warns_naming_the_card_that_diverged(self, caplog) -> None:
        payload = {
            "data": [
                {"name": "CUDA0", "model": 8 * GIB},
                {"name": "CUDA1", "model": 2 * GIB},
            ]
        }
        with caplog.at_level(logging.WARNING):
            warned = check_memory_report(
                WorkerRole.CHAT,
                "big-model",
                10 * GIB,
                {"CUDA0": 5 * GIB, "CUDA1": 5 * GIB},
                payload,
            )
        assert warned
        assert "CUDA0" in caplog.text

    def test_scalar_comparison_when_no_per_device_estimate(self, caplog) -> None:
        payload = {"data": [{"name": "CUDA0", "model": 8 * GIB}]}
        with caplog.at_level(logging.WARNING):
            warned = check_memory_report(WorkerRole.CHAT, "m", 4 * GIB, {}, payload)
        assert warned

    def test_an_empty_report_is_said_not_swallowed(self, caplog) -> None:
        # The engine took the flag but reported nothing lilbee can use; silence
        # here would read as "estimate fine" forever, like the log-format drift.
        # Said via the log, but no divergence to surface on health.
        with caplog.at_level(logging.WARNING):
            warned = check_memory_report(
                WorkerRole.CHAT, "m", 4 * GIB, {"CUDA0": 4 * GIB}, {"data": []}
            )
        assert warned is None
        assert "unverified" in caplog.text

    def test_host_rows_never_charge_a_card(self, caplog) -> None:
        payload = {
            "data": [
                {"name": "CUDA0", "model": 4 * GIB},
                {"name": "Host", "model": 40 * GIB},
            ]
        }
        with caplog.at_level(logging.WARNING):
            warned = check_memory_report(WorkerRole.CHAT, "m", 4 * GIB, {"CUDA0": 4 * GIB}, payload)
        assert not warned


_SPILLED_PAYLOAD = {
    "n_layer": 64,
    "data": [
        {"name": "CUDA0", "model": 10 * GIB, "context": 11 * GIB, "compute": GIB // 2},
        {"name": "Host", "model": 6 * GIB, "context": 0, "compute": 0},
    ],
}


class TestHostSpillWarning:
    """The engine's fit leaving chat weights in system memory is said once, in plain words."""

    def test_a_host_row_past_the_estimate_warns_in_plain_words(self, caplog) -> None:
        with caplog.at_level(logging.WARNING):
            check_memory_report(
                WorkerRole.CHAT, "qwen-32b", 0, None, _SPILLED_PAYLOAD, est_host_bytes=GIB
            )
        spills = [r.getMessage() for r in caplog.records if "system memory" in r.getMessage()]
        assert spills == [
            "The chat model qwen-32b does not fit in GPU memory: the engine keeps 6.0 GiB "
            "of it in system memory, where it runs slower. Free GPU memory or use a "
            "smaller model."
        ]

    def test_a_small_spill_reads_in_mib_and_not_as_zero_gib(self, caplog) -> None:
        payload = {
            "data": [
                {"name": "CUDA0", "model": 4 * GIB},
                {"name": "Host", "model": 40 * 1024**2},
            ]
        }
        with caplog.at_level(logging.WARNING):
            check_memory_report(
                WorkerRole.CHAT, "qwen-8b", 0, None, payload, est_host_bytes=10 * 1024**2
            )
        spills = [r.getMessage() for r in caplog.records if "system memory" in r.getMessage()]
        assert spills == [
            "The chat model qwen-8b does not fit in GPU memory: the engine keeps 40 MiB "
            "of it in system memory, where it runs slower. Free GPU memory or use a "
            "smaller model."
        ]

    def test_a_small_spill_in_the_engine_log_reads_in_mib(self, tmp_path: Path, caplog) -> None:
        readback.engine_log_path(tmp_path, "chat-0").write_text(
            "load_tensors:   CPU_Mapped model buffer size =    40.00 MiB\n"
            "load_tensors:        CUDA0 model buffer size = 4096.00 MiB\n",
            encoding="utf-8",
        )
        with caplog.at_level(logging.WARNING):
            check_launch(
                tmp_path,
                "chat-0",
                WorkerRole.CHAT,
                "qwen-8b",
                4 * GIB,
                est_host_bytes=10 * 1024**2,
            )
        spills = [r.getMessage() for r in caplog.records if "system memory" in r.getMessage()]
        assert len(spills) == 1
        assert "keeps 40 MiB of it in system memory" in spills[0]

    def test_a_full_offload_host_row_is_quiet(self, caplog) -> None:
        # Every layer on the card still leaves the token embedding on the host.
        payload = {
            "data": [{"name": "CUDA0", "model": 4 * GIB}, {"name": "Host", "model": GIB // 2}]
        }
        with caplog.at_level(logging.WARNING):
            check_memory_report(WorkerRole.CHAT, "qwen-8b", 0, None, payload, est_host_bytes=GIB)
        assert not [r for r in caplog.records if "system memory" in r.getMessage()]

    @pytest.mark.parametrize(
        ("host_bytes", "warns"),
        [
            (5 * GIB - 1, False),
            (5 * GIB, False),
            (5 * GIB + 1, True),
            (4 * GIB + GIB // 2, False),
            (4 * GIB, False),
            (3 * GIB, False),
        ],
    )
    def test_the_warning_starts_just_past_a_quarter_over_the_estimate(
        self, caplog, host_bytes: int, warns: bool
    ) -> None:
        # The estimate is 4 GiB, so the quarter tolerance puts the limit at 5 GiB.
        payload = {
            "data": [{"name": "CUDA0", "model": 4 * GIB}, {"name": "Host", "model": host_bytes}]
        }
        with caplog.at_level(logging.WARNING):
            check_memory_report(
                WorkerRole.CHAT, "qwen-8b", 0, None, payload, est_host_bytes=4 * GIB
            )
        spills = [r for r in caplog.records if "system memory" in r.getMessage()]
        assert bool(spills) is warns
        assert all(r.levelno == logging.WARNING for r in spills)

    def test_no_host_estimate_says_nothing(self, caplog) -> None:
        # 0 means the engine's fit does not run for the launch (a user layer count).
        with caplog.at_level(logging.WARNING):
            check_memory_report(WorkerRole.CHAT, "qwen-32b", 0, None, _SPILLED_PAYLOAD)
        assert not [r for r in caplog.records if "system memory" in r.getMessage()]

    @pytest.mark.parametrize("share_bound", [True, False])
    def test_the_spill_names_the_setting_only_where_it_limits_the_model(
        self, tmp_path: Path, caplog, share_bound: bool
    ) -> None:
        readback.engine_log_path(tmp_path, "chat-0").write_text(
            "load_tensors:   CPU_Mapped model buffer size =  5894.48 MiB\n"
            "load_tensors:        CUDA0 model buffer size = 10547.92 MiB\n",
            encoding="utf-8",
        )
        spills: list = []

        check_launch(
            tmp_path,
            "chat-0",
            WorkerRole.CHAT,
            "qwen-32b",
            10 * GIB,
            est_host_bytes=GIB,
            spills=spills,
            share_bound=share_bound,
        )
        check_memory_report(
            WorkerRole.CHAT,
            "qwen-32b",
            0,
            None,
            _SPILLED_PAYLOAD,
            est_host_bytes=GIB,
            spills=spills,
            share_bound=share_bound,
        )

        remedy = "Raise usable_vram_fraction" if share_bound else "Free GPU memory"
        assert [s.remedy for s in spills] == [f"{remedy} or use a smaller model."] * 2
        room = "the GPU memory that usable_vram_fraction allows" if share_bound else "GPU memory"
        warned = [r.getMessage() for r in caplog.records if "system memory" in r.getMessage()]
        assert [f"does not fit in {room}:" in message for message in warned] == [True, True]

    @pytest.mark.parametrize("argv", [["/bin/llama-server", MEMORY_FLAG], ["/bin/llama-server"]])
    def test_a_started_engine_spill_reads_the_share_from_its_launch(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog, argv: list[str]
    ) -> None:
        monkeypatch.setattr(
            sm, "_probe_client", lambda: _FakeClient(lambda _url: _MemoryResponse(_SPILLED_PAYLOAD))
        )
        manager = _manager_with_launch(tmp_path, argv)
        launch = next(iter(manager._launch_by_model.values()))
        launch.est_host_bytes = GIB
        launch.share_bound = True
        log_path = readback.engine_log_path(manager.log_path.parent, "chat-0")
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text(
            "load_tensors:   CPU_Mapped model buffer size =  5894.48 MiB\n"
            "load_tensors:        CUDA0 model buffer size =  4096.00 MiB\n",
            encoding="utf-8",
        )

        with caplog.at_level(logging.WARNING):
            manager._check_estimates({"chat-0"})

        spills = [r.getMessage() for r in caplog.records if "system memory" in r.getMessage()]
        assert len(spills) == 1
        assert "Raise usable_vram_fraction" in spills[0]

    def test_the_log_path_reads_the_host_buffers(self, tmp_path: Path, caplog) -> None:
        readback.engine_log_path(tmp_path, "chat-0").write_text(
            "load_tensors:   CPU_Mapped model buffer size =  5894.48 MiB\n"
            "load_tensors:        CUDA0 model buffer size = 10547.92 MiB\n",
            encoding="utf-8",
        )
        with caplog.at_level(logging.WARNING):
            check_launch(
                tmp_path, "chat-0", WorkerRole.CHAT, "qwen-32b", 10 * GIB, est_host_bytes=GIB
            )
        spills = [r.getMessage() for r in caplog.records if "system memory" in r.getMessage()]
        assert len(spills) == 1
        assert "keeps 5.8 GiB of it in system memory" in spills[0]

    def test_host_kv_and_compute_buffers_are_not_a_weight_spill_in_the_memory_report(
        self, caplog
    ) -> None:
        payload = {
            "data": [
                {"name": "CUDA0", "model": 10 * GIB},
                {"name": "Host", "model": 0, "context": 8 * GIB, "compute": 2 * GIB, "mmproj": GIB},
            ]
        }
        with caplog.at_level(logging.WARNING):
            check_memory_report(WorkerRole.CHAT, "qwen-32b", 0, None, payload, est_host_bytes=GIB)
        assert not [r for r in caplog.records if "system memory" in r.getMessage()]

    def test_host_kv_and_compute_buffers_are_not_a_weight_spill_in_the_log(
        self, tmp_path: Path, caplog
    ) -> None:
        readback.engine_log_path(tmp_path, "chat-0").write_text(
            "load_tensors:        CUDA0 model buffer size = 10547.92 MiB\n"
            "llama_kv_cache:  CUDA_Host KV buffer size =  8192.00 MiB\n"
            "sched_reserve:  CUDA_Host compute buffer size =  2048.00 MiB\n"
            "llama_context:  CUDA_Host  output buffer size =     0.58 MiB\n",
            encoding="utf-8",
        )
        with caplog.at_level(logging.WARNING):
            check_launch(
                tmp_path, "chat-0", WorkerRole.CHAT, "qwen-32b", 10 * GIB, est_host_bytes=GIB
            )
        assert not [r for r in caplog.records if "system memory" in r.getMessage()]

    def test_a_weight_spill_names_the_weights_and_not_the_host_kv_beside_them(
        self, tmp_path: Path, caplog
    ) -> None:
        readback.engine_log_path(tmp_path, "chat-0").write_text(
            "load_tensors:   CPU_Mapped model buffer size =  5894.48 MiB\n"
            "load_tensors:        CUDA0 model buffer size = 10547.92 MiB\n"
            "llama_kv_cache:  CUDA_Host KV buffer size =  8192.00 MiB\n",
            encoding="utf-8",
        )
        with caplog.at_level(logging.WARNING):
            check_launch(
                tmp_path, "chat-0", WorkerRole.CHAT, "qwen-32b", 10 * GIB, est_host_bytes=GIB
            )
        spills = [r.getMessage() for r in caplog.records if "system memory" in r.getMessage()]
        assert len(spills) == 1
        assert "keeps 5.8 GiB of it in system memory" in spills[0]

    def test_the_spill_is_said_once_per_start(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog
    ) -> None:
        monkeypatch.setattr(
            sm, "_probe_client", lambda: _FakeClient(lambda _url: _MemoryResponse(_SPILLED_PAYLOAD))
        )
        manager = _manager_with_launch(tmp_path, ["/bin/llama-server", MEMORY_FLAG])
        launch = next(iter(manager._launch_by_model.values()))
        launch.est_host_bytes = GIB
        with caplog.at_level(logging.WARNING):
            manager._check_estimates({"chat-0"})
            manager._check_estimates({"chat-0"})
        spills = [r for r in caplog.records if "system memory" in r.getMessage()]
        assert len(spills) == 1

    def test_a_log_mode_spill_is_said_from_the_engine_log(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog
    ) -> None:
        manager = _manager_with_launch(tmp_path, ["/bin/llama-server"])
        launch = next(iter(manager._launch_by_model.values()))
        launch.est_host_bytes = GIB
        log_path = readback.engine_log_path(manager.log_path.parent, "chat-0")
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text(
            "load_tensors:   CPU_Mapped model buffer size =  5894.48 MiB\n"
            "load_tensors:        CUDA0 model buffer size =  4096.00 MiB\n",
            encoding="utf-8",
        )
        with caplog.at_level(logging.WARNING):
            manager._check_estimates({"chat-0"})
        spills = [r for r in caplog.records if "system memory" in r.getMessage()]
        assert len(spills) == 1


class TestSupportsMemoryReadback:
    def _binary_with_help(self, monkeypatch: pytest.MonkeyPatch, help_text: str) -> Path:
        class _Done:
            stdout = help_text
            stderr = ""

        monkeypatch.setattr(binary_mod.subprocess, "run", lambda *a, **k: _Done())
        return Path("/fake/llama-server")

    def test_true_when_help_lists_the_flag(self, monkeypatch: pytest.MonkeyPatch) -> None:
        binary = self._binary_with_help(monkeypatch, "--metrics\n--memory\n--slots")
        assert supports_memory_readback(binary)

    def test_false_when_help_lacks_the_flag(self, monkeypatch: pytest.MonkeyPatch) -> None:
        binary = self._binary_with_help(monkeypatch, "--metrics\n--slots")
        assert not supports_memory_readback(binary)

    def test_true_when_an_indented_option_line_lists_the_flag(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        binary = self._binary_with_help(
            monkeypatch, "  -t,    --threads N   threads\n         --memory      memory endpoint"
        )
        assert supports_memory_readback(binary)

    def test_a_longer_flag_is_not_mistaken_for_it(self, monkeypatch: pytest.MonkeyPatch) -> None:
        binary = self._binary_with_help(monkeypatch, "--memory-f32 use f32 for memory")
        assert not supports_memory_readback(binary)

    def test_a_binary_that_cannot_run_reads_as_unsupported(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def _boom(*a, **k):
            raise OSError("no such file")

        monkeypatch.setattr(binary_mod.subprocess, "run", _boom)
        assert not supports_memory_readback(Path("/missing/llama-server"))

    def test_the_answer_is_cached_per_binary(self, monkeypatch: pytest.MonkeyPatch) -> None:
        calls = []

        class _Done:
            stdout = "--memory"
            stderr = ""

        def _run(*a, **k):
            calls.append(a)
            return _Done()

        monkeypatch.setattr(binary_mod.subprocess, "run", _run)
        binary = Path("/fake/llama-server")
        assert supports_memory_readback(binary)
        assert supports_memory_readback(binary)
        assert len(calls) == 1


class TestEngineAdvertises:
    """A launch flag goes out only on the binary's own --help listing it."""

    _HELP = (
        "-fitt, --fit-target MiB0,MiB1   target margin per device\n"
        "-kvu,  --kv-unified, -no-kvu, --no-kv-unified\n"
    )

    def _binary(self, monkeypatch: pytest.MonkeyPatch, help_text: str) -> Path:
        class _Done:
            stdout = help_text
            stderr = ""

        monkeypatch.setattr(binary_mod.subprocess, "run", lambda *a, **k: _Done())
        return Path("/fake/llama-server")

    def test_a_listed_flag_is_advertised(self, monkeypatch: pytest.MonkeyPatch) -> None:
        binary = self._binary(monkeypatch, self._HELP)
        assert readback.engine_advertises(binary, "--fit-target")
        assert readback.engine_advertises(binary, "--kv-unified")

    def test_a_longer_flag_does_not_advertise_its_prefix(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # b9665, the cu121 cell's engine, has --kv-unified but not the per-slot cap.
        binary = self._binary(monkeypatch, self._HELP)
        assert not readback.engine_advertises(binary, "--kv-unified-per-slot")
        assert not readback.engine_advertises(binary, "--fit")

    def test_a_binary_that_cannot_run_advertises_nothing(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def _boom(*a, **k):
            raise OSError("no such file")

        monkeypatch.setattr(binary_mod.subprocess, "run", _boom)
        assert not readback.engine_advertises(Path("/missing/llama-server"), "--fit-target")


class TestArgvAndSwapConfig:
    def _argv(self, *, memory_endpoint: bool) -> list[str]:
        return build_server_argv(
            binary=Path("/bin/llama-server"),
            spec=ROLE_SPECS[WorkerRole.CHAT],
            model_path=Path("/m/c.gguf"),
            devices=(0,),
            n_gpu_layers=99,
            slots=1,
            ctx_per_slot=4096,
            memory_endpoint=memory_endpoint,
        )

    def test_flag_rides_the_argv_when_the_engine_has_the_endpoint(self) -> None:
        assert MEMORY_FLAG in self._argv(memory_endpoint=True)

    def test_flag_is_absent_by_default(self) -> None:
        # A stock engine rejects unknown flags at launch; the flag must never
        # reach a binary that did not advertise it.
        assert MEMORY_FLAG not in self._argv(memory_endpoint=False)

    def _config(self, argv: list[str], tmp_path: Path) -> dict:
        launch = InstanceLaunch(
            role=WorkerRole.CHAT, argv=argv, env_overrides={}, model="chat-model"
        )
        log_path = readback.engine_log_of(LLAMA, launch, tmp_path)
        engine_logs = {} if log_path is None else {launch.model_id: log_path}
        rendered = build_swap_config(
            [launch],
            {launch.model_id: 5900},
            engine_logs=engine_logs,
            key=key_for([launch]),
        )
        return json.loads(rendered)["models"][launch.model_id]

    def test_memory_mode_launch_gets_its_own_log_at_the_default_verbosity(
        self, tmp_path: Path
    ) -> None:
        entry = self._config(["/bin/llama-server", MEMORY_FLAG], tmp_path)
        log_file = tmp_path / "engine-chat-0.log"
        assert entry["env"] == [
            f"{readback.ENV_LOG_FILE}={log_file}",
            f"{readback.ENV_ARG_LOG_FILE}={log_file}",
        ]

    def test_log_mode_launch_keeps_the_trace_log_env(self, tmp_path: Path) -> None:
        entry = self._config(["/bin/llama-server"], tmp_path)
        assert any(var.startswith(readback.ENV_LOG_FILE) for var in entry["env"])


class _MemoryResponse:
    status_code = 200

    def __init__(self, payload: dict) -> None:
        self._payload = payload

    def json(self) -> dict:
        return self._payload


def _manager_with_launch(
    tmp_path: Path, argv: list[str], port: int | None = 5901
) -> sm.SwapManager:
    manager = sm.SwapManager(tmp_path, SwapGroup.CHAT)
    launch = InstanceLaunch(
        role=WorkerRole.CHAT,
        argv=argv,
        env_overrides={},
        model="chat-model",
        est_vram_bytes=4 * GIB,
        est_vram_by_device={"CUDA0": 4 * GIB},
    )
    enrol_launch(manager, launch)
    if port is not None:
        manager._member_port_by_model = {launch.model_id: port}
    return manager


class TestSwapManagerRouting:
    def test_memory_launch_checks_the_endpoint_not_the_log(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog
    ) -> None:
        payload = {"data": [{"name": "CUDA0", "model": 4 * GIB}]}
        urls: list[str] = []

        def _responder(url):
            urls.append(url)
            return _MemoryResponse(payload)

        monkeypatch.setattr(sm, "_probe_client", lambda: _FakeClient(_responder))
        log_checks: list[str] = []
        monkeypatch.setattr(sm, "check_launch", lambda *a, **k: log_checks.append("log"))
        monkeypatch.setattr(sm, "report_missing_log", lambda *a, **k: log_checks.append("missing"))
        manager = _manager_with_launch(tmp_path, ["/bin/llama-server", MEMORY_FLAG])
        with caplog.at_level(logging.WARNING):
            manager._check_estimates({"chat-0"})
        assert urls == ["http://127.0.0.1:5901/memory"]
        assert log_checks == []
        assert not caplog.records  # report matches the estimate exactly

    def test_log_launch_keeps_the_existing_path(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        log_checks: list[str] = []
        monkeypatch.setattr(sm, "check_launch", lambda *a, **k: log_checks.append("log"))
        monkeypatch.setattr(sm, "report_missing_log", lambda *a, **k: False)
        monkeypatch.setattr(
            sm, "_probe_client", lambda: pytest.fail("log mode must not touch HTTP")
        )
        manager = _manager_with_launch(tmp_path, ["/bin/llama-server"])
        manager._check_estimates({"chat-0"})
        assert log_checks == ["log"]

    def test_an_unanswered_endpoint_is_said_not_swallowed(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog
    ) -> None:
        import httpx

        def _refuse(url):
            raise httpx.ConnectError("refused")

        monkeypatch.setattr(sm, "_probe_client", lambda: _FakeClient(_refuse))
        manager = _manager_with_launch(tmp_path, ["/bin/llama-server", MEMORY_FLAG])
        with caplog.at_level(logging.WARNING):
            manager._check_estimates({"chat-0"})
        assert "unverified" in caplog.text

    def test_an_unsized_launch_fetches_but_compares_nothing(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog
    ) -> None:
        # est_vram_bytes=0 marks a model the estimator could not size; there is
        # no figure to compare against, so the report is fetched (proving the
        # endpoint works) and the check ends without a warning.
        urls: list[str] = []

        def _responder(url):
            urls.append(url)
            return _MemoryResponse({"data": [{"name": "CUDA0", "model": GIB}]})

        monkeypatch.setattr(sm, "_probe_client", lambda: _FakeClient(_responder))
        compared: list[str] = []
        monkeypatch.setattr(sm, "check_memory_report", lambda *a, **k: compared.append("cmp"))
        manager = _manager_with_launch(tmp_path, ["/bin/llama-server", MEMORY_FLAG])
        manager._launch_by_model["chat-0"] = InstanceLaunch(
            role=WorkerRole.CHAT,
            argv=["/bin/llama-server", MEMORY_FLAG],
            env_overrides={},
            model="chat-model",
        )
        with caplog.at_level(logging.WARNING):
            manager._check_estimates({"chat-0"})
        assert len(urls) == 1
        assert compared == []
        assert not caplog.records

    def test_bound_manager_without_ports_skips_quietly(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog
    ) -> None:
        monkeypatch.setattr(
            sm, "_probe_client", lambda: pytest.fail("no port known, nothing to fetch")
        )
        manager = _manager_with_launch(tmp_path, ["/bin/llama-server", MEMORY_FLAG], port=None)
        with caplog.at_level(logging.WARNING):
            manager._check_estimates({"chat-0"})
        assert not caplog.records


class _FakeClient:
    def __init__(self, responder) -> None:
        self._responder = responder

    def get(self, url, headers=None, timeout=None):
        return self._responder(url)
