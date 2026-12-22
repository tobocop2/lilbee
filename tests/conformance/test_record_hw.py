"""The GPU recording driver starts each engine on the GPU, checks the device and refuses a CPU run.

The engine is a script that listens on the port in its command line. Everything else is real:
the adapters build the command line, the driver starts the process, and the recorder's own
device check reads the reply and the log.
"""

from __future__ import annotations

import hashlib
import json
import re
import socket
import stat
import sys
import urllib.error
import urllib.request
from collections.abc import Iterator
from contextlib import ExitStack
from pathlib import Path
from typing import Any

import pytest

from lilbee.app import engine_service
from lilbee.catalog import runnable
from lilbee.providers.fleet import host_caps
from lilbee.providers.fleet.engine_manifest import cell_key
from lilbee.providers.fleet.engines.base import EngineName
from lilbee.providers.fleet.engines.choice import ADAPTERS
from lilbee.providers.fleet.engines.llama import pack_backend
from lilbee.providers.roles import WorkerRole
from tests._reserved_port import reserved_port
from tests.conformance import record_cpu_compare, record_hw
from tests.conformance.record_cpu_compare import Model

_ENGINE = """#!{python}
import json
import os
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

argv = sys.argv[1:]
if "--help" in argv:
    print("usage: engine [options]")
    flags = ("--memory", "--alias", "--no-context-shift", "--flash-attn", "--mmproj", "--pooling")
    for flag in flags:
        print(f"  {{flag}} VALUE  an option line")
    sys.exit(0)
if "--version" in argv:
    print(os.environ.get("FAKE_HW_VERSION", "OpenVINO Model Server 2026.4.1.abc"))
    sys.exit(0)
mode = os.environ["FAKE_HW_DEVICE"]
if mode == "die":
    sys.exit(3)
port = int(argv[argv.index("--rest_port" if "--rest_port" in argv else "--port") + 1])
if mode in ("cuda", "log-only"):
    print("Starting FlashBert model on Cuda(CudaDevice(DeviceId(0)))", flush=True)
print("env", os.environ.get("HW_RUNTIME"), os.environ.get("HW_TARGET"), flush=True)


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        rows = {{"cuda": "CUDA0", "cpu": "CPU", "vulkan": "Vulkan0"}}
        ready = "/v2/health/ready" if "--rest_port" in argv else "/health"
        if self.path == ready:
            body = b"ok"
        elif self.path == "/memory" and mode in rows:
            body = json.dumps({{"data": [{{"name": rows[mode], "model": 1}}]}}).encode()
        else:
            self.send_response(404)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


class SharedPortServer(ThreadingHTTPServer):
    allow_reuse_port = True


SharedPortServer(("127.0.0.1", port), Handler).serve_forever()
"""
_RESULTS_PAGE = """# Engine results

| Recording | Roles | Machine | Result | Version | Fixture |
|---|---|---|---|---|---|
| llama.cpp-cpu | chat, embed | CPU host | pass, 2 of 2 steps | 1.0 | `llama.cpp-cpu.json` |
| tei-hw | embed, rerank | NVIDIA GPU | not recorded |  |  |
| lemonade | chat | AMD NPU | not recorded, no machine |  |  |

**Experimental.** Text after the table.
"""
_CELL = "linux-x86_64-cuda-sm89"
_BACKEND = "cuda-sm89"
_L4 = {
    "driver": "570.0",
    "cuda_driver": 12080,
    "gpus": [{"name": "NVIDIA L4", "cc": [8, 9]}],
}


def _host(nvidia: dict[str, Any] | None) -> host_caps.HostCaps:
    return host_caps.collect(
        system="Linux", machine="x86_64", cpu_info={"flags": ["avx2"]}, nvidia=nvidia
    )


def _answers(url: str) -> bool:
    try:
        urllib.request.urlopen(url + "/health", timeout=1)  # noqa: S310  a local http URL
    except (urllib.error.URLError, OSError):
        return False
    return True


def _wrapper(script: Path) -> Path:
    """A launcher that runs *script* with Python and does not replace itself with it.

    The engine is then a child of the launcher. Windows cannot start a shebang script, so it gets
    a ``.cmd`` file; other systems get a ``/bin/sh`` file of the same shape.
    """
    if sys.platform == "win32":
        shim = script.with_suffix(".cmd")
        shim.write_text(
            f'@"{sys.executable}" "{script}" %*\r\n@exit /b %ERRORLEVEL%\r\n', encoding="ascii"
        )
        return shim
    shim = script.with_name(script.name + "-wrapper")
    shim.write_text(f'#!/bin/sh\n"{sys.executable}" "{script}" "$@"\nexit $?\n', encoding="utf-8")
    shim.chmod(shim.stat().st_mode | stat.S_IXUSR)
    return shim


class _Run:
    """One call of the driver with the install, the model fetch and the recorder replaced."""

    def __init__(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
        ports: ExitStack,
        *,
        wrapped: bool = False,
    ) -> None:
        self.tmp = tmp_path
        self.commands: list[list[str]] = []
        self.installs: list[str] = []
        self.cell = _CELL
        self.recorder_code = 0
        self.installed_backend = _BACKEND
        self.results = tmp_path / "engine-results.md"
        self.results.write_text(_RESULTS_PAGE, encoding="utf-8")
        script = tmp_path / "engine"
        script.write_text(_ENGINE.format(python=sys.executable), encoding="utf-8")
        script.chmod(script.stat().st_mode | stat.S_IXUSR)
        binary = _wrapper(script) if wrapped or sys.platform == "win32" else script
        self.binary = binary
        monkeypatch.setattr(runnable, "session_host", lambda: _host(_L4))
        monkeypatch.setattr(engine_service, "install", self._install)
        for adapter in ADAPTERS.values():
            monkeypatch.setattr(type(adapter), "binary", lambda _self: binary, raising=False)
        monkeypatch.setattr(type(ADAPTERS[EngineName.OVMS]), "user_binary", lambda _self: binary)
        monkeypatch.setattr(record_hw, "fetch_model", self._fetch)
        monkeypatch.setattr(
            record_hw,
            "_free_ports",
            lambda n: [ports.enter_context(reserved_port()) for _ in range(n)],
        )
        monkeypatch.setattr(record_hw.subprocess, "call", self._record)

    def _install(self, name: str) -> engine_service.InstalledBuild:
        self.installs.append(name)
        return engine_service.InstalledBuild(name, "9.9", self.installed_backend)

    def _fetch(self, model: Model, root: Path) -> Path:
        path = self.tmp / "models" / model.folder / model.file
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"x")
        return path

    def _record(self, command: list[str]) -> int:
        """Stand in for the recorder: it writes the recording and its log, as the real one does."""
        self.commands.append(command)
        out = Path(_flag(command, "--out"))
        out.parent.mkdir(parents=True, exist_ok=True)
        name = _flag(command, "--server")
        steps = ["embed", "rerank", "named"]
        doc = {
            "server": name,
            "version": _flag(command, "--version"),
            "roles": _flag(command, "--roles").split(","),
            "results": {step: {"ok": True, "detail": ""} for step in steps},
        }
        out.write_text(json.dumps(doc), encoding="utf-8")
        lines = [f"engine: {name}", "backend: cuda", "models: x"]
        lines += [f"STEP {name} {step} ok=True" for step in steps]
        out.with_suffix(".log").write_text("\n".join(lines) + "\n", encoding="utf-8")
        return self.recorder_code

    def main(self, engine: str, *extra: str, backend: str = "cuda") -> int:
        return record_hw.main(
            [
                "--engine",
                engine,
                "--cell",
                _CELL,
                "--backend",
                backend,
                "--name",
                f"{engine}-hw",
                "--models",
                str(self.tmp / "models"),
                "--logs",
                str(self.tmp / "logs"),
                "--out-dir",
                str(self.tmp / "out"),
                "--results-doc",
                str(self.results),
                *extra,
            ]
        )


@pytest.fixture
def ports() -> Iterator[ExitStack]:
    """The ports reserved for the stand-in engines of one test."""
    with ExitStack() as held:
        yield held


@pytest.fixture
def run(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, ports: ExitStack) -> _Run:
    monkeypatch.setenv("FAKE_HW_DEVICE", "cuda")
    return _Run(monkeypatch, tmp_path, ports)


@pytest.fixture
def wrapped_run(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, ports: ExitStack) -> _Run:
    """A run whose engine starts through a launcher, as on Windows, on every system."""
    monkeypatch.setenv("FAKE_HW_DEVICE", "cuda")
    return _Run(monkeypatch, tmp_path, ports, wrapped=True)


def _flag(command: list[str], name: str) -> str:
    return command[command.index(name) + 1]


class TestFreePorts:
    def test_the_os_picks_distinct_ports_that_can_be_bound(self) -> None:
        ports = record_hw._free_ports(4)
        assert len(set(ports)) == 4
        for port in ports:
            with socket.socket() as sock:
                sock.bind(("127.0.0.1", port))

    def test_no_socket_closes_before_every_port_is_bound(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        events: list[str] = []

        class _Sock:
            def bind(self, address: tuple[str, int]) -> None:
                events.append("bind")
                self.port = 40000 + events.count("bind")

            def getsockname(self) -> tuple[str, int]:
                return ("127.0.0.1", self.port)

            def close(self) -> None:
                events.append("close")

        monkeypatch.setattr(record_hw.socket, "socket", _Sock)
        ports = record_hw._free_ports(3)
        assert events == ["bind"] * 3 + ["close"] * 3
        assert ports == [40001, 40002, 40003]


class TestLaunch:
    def _argv(self, run: _Run, engine: EngineName, role: WorkerRole) -> list[str]:
        model = record_hw._MODELS[engine][role]
        part = record_hw.Part(role, model, run.tmp / model.folder / model.file, "served")
        return record_hw.launch_argv(ADAPTERS[engine], part, run.binary, None, 8123)

    def test_mistral_runs_on_the_gpu(self, run: _Run) -> None:
        argv = self._argv(run, EngineName.MISTRAL, WorkerRole.CHAT)
        assert argv[argv.index("--port") + 1] == "8123"
        assert "--cpu" not in argv
        assert argv[argv.index("--paged-attn") + 1] == "off"

    def test_llama_offloads_every_layer_and_names_no_device(self, run: _Run) -> None:
        argv = self._argv(run, EngineName.LLAMA, WorkerRole.CHAT)
        assert int(_flag(argv, "--n-gpu-layers")) != 0
        assert "--device" not in argv
        assert _flag(argv, "--alias") == "served"
        assert _flag(argv, "--port") == "8123"

    def test_llama_asks_for_the_memory_route_when_the_binary_has_it(self, run: _Run) -> None:
        assert "--memory" in self._argv(run, EngineName.LLAMA, WorkerRole.CHAT)

    def test_an_engine_without_the_memory_route_logs_the_device_of_each_model(
        self, run: _Run, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("LLAMA_ARG_LOG_VERBOSITY", raising=False)
        monkeypatch.delenv("LLAMA_LOG_VERBOSITY", raising=False)
        adapter = ADAPTERS[EngineName.LLAMA]
        env = record_hw.engine_env(adapter, Path("/engine/bin"), ["engine", "--port", "8123"])
        assert env["LLAMA_ARG_LOG_VERBOSITY"] == "4"
        assert env["LLAMA_LOG_VERBOSITY"] == "4"

    def test_an_engine_with_the_memory_route_keeps_its_log_level(
        self, run: _Run, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("LLAMA_ARG_LOG_VERBOSITY", raising=False)
        monkeypatch.delenv("LLAMA_LOG_VERBOSITY", raising=False)
        adapter = ADAPTERS[EngineName.LLAMA]
        env = record_hw.engine_env(
            adapter, Path("/engine/bin"), ["engine", "--memory", "--port", "8123"]
        )
        assert "LLAMA_ARG_LOG_VERBOSITY" not in env

    def test_llama_vision_carries_the_projector(self, run: _Run) -> None:
        model = record_hw._MODELS[EngineName.LLAMA][WorkerRole.VISION]
        part = record_hw.Part(WorkerRole.VISION, model, run.tmp / "v.gguf", "served")
        projector = run.tmp / "mmproj.gguf"
        argv = record_hw.launch_argv(ADAPTERS[EngineName.LLAMA], part, run.binary, projector, 8123)
        assert _flag(argv, "--mmproj") == str(projector)

    def test_tei_takes_the_port_at_the_end(self, run: _Run) -> None:
        argv = self._argv(run, EngineName.TEI, WorkerRole.EMBED)
        assert argv[-2:] == ["--port", "8123"]

    def test_tei_keeps_the_cards_visible(self) -> None:
        env = ADAPTERS[EngineName.TEI].target_env(record_hw.RoleTarget.GPU, 1)
        assert "CUDA_VISIBLE_DEVICES" not in env


class TestRun:
    def test_a_cuda_run_records_each_role_and_stops_the_servers(
        self, run: _Run, tmp_path: Path
    ) -> None:
        assert run.main("mistral.rs") == 0
        (command,) = run.commands
        assert command[:3] == [sys.executable, "-m", "tests.conformance.record_presets"]
        assert "--strict" in command
        assert _flag(command, "--engine") == "mistral.rs"
        assert _flag(command, "--backend") == "cuda"
        assert _flag(command, "--roles") == "chat,embed,vision"
        assert _flag(command, "--models") == "chat=default,embed=default,vision=default"
        assert _flag(command, "--version") == "mistral.rs 9.9 " + _CELL
        assert _flag(command, "--server") == "mistral.rs-hw"
        assert "--paged-attn off" in _flag(command, "--server-flags")
        assert _flag(command, "--out") == str(tmp_path / "out" / "mistral.rs-hw.json")
        assert Path(_flag(command, "--engine-log")).name.startswith("mistral.rs-chat-")
        assert "--embed-url" in command
        assert "--vision-url" in command
        assert "--rerank-url" not in command
        assert not _answers(_flag(command, "--url"))
        assert not _answers(_flag(command, "--embed-url"))

    def test_a_run_stops_an_engine_that_a_launcher_started(self, wrapped_run: _Run) -> None:
        assert wrapped_run.main("mistral.rs") == 0
        (command,) = wrapped_run.commands
        assert not _answers(_flag(command, "--url"))
        assert not _answers(_flag(command, "--embed-url"))

    def test_tei_puts_the_embedder_first_and_the_reranker_beside_it(self, run: _Run) -> None:
        assert run.main("tei") == 0
        (command,) = run.commands
        assert _flag(command, "--roles") == "embed,rerank"
        assert _flag(command, "--models") == "embed=st_embed,rerank=bge-reranker-v2-m3"
        assert "--embed-url" not in command
        assert _flag(command, "--url") != _flag(command, "--rerank-url")

    @pytest.mark.parametrize(
        ("engine", "roles", "models"),
        [
            (
                "llama.cpp",
                "chat,embed,rerank,vision",
                "chat=Qwen3-1.7B-Q8_0,embed=Qwen3-Embedding-0.6B-Q8_0,"
                "rerank=bge-reranker-v2-m3-Q8_0,vision=SmolVLM-256M-Instruct-Q8_0",
            ),
            (
                "ik_llama.cpp",
                "chat,embed",
                "chat=Qwen3-1.7B-Q8_0,embed=Qwen3-Embedding-0.6B-Q8_0",
            ),
        ],
    )
    def test_the_llama_family_names_each_server_by_the_stem_of_its_file(
        self, run: _Run, engine: str, roles: str, models: str
    ) -> None:
        assert run.main(engine) == 0
        (command,) = run.commands
        assert _flag(command, "--roles") == roles
        assert _flag(command, "--models") == models

    def test_the_log_alone_proves_the_device_of_an_engine_with_no_memory_route(
        self, run: _Run, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("FAKE_HW_DEVICE", "log-only")
        assert run.main("tei") == 0
        assert len(run.commands) == 1

    def test_the_engine_starts_with_the_environment_of_its_adapter_on_the_gpu(
        self, run: _Run, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        tei = type(ADAPTERS[EngineName.TEI])
        started_with: list[Path] = []

        def runtime_env(_self: object, binary: Path) -> dict[str, str]:
            started_with.append(binary)
            return {"HW_RUNTIME": "libs"}

        monkeypatch.setattr(tei, "runtime_env", runtime_env)
        monkeypatch.setattr(
            tei, "target_env", lambda _self, target, cards: {"HW_TARGET": target.value}
        )
        assert run.main("tei") == 0
        (log,) = (run.tmp / "logs").glob("tei-embed-*.log")
        assert "env libs gpu" in log.read_text(encoding="utf-8")
        # TEI runs two servers (embed and rerank); each start passes the same binary.
        assert started_with == [run.binary, run.binary]

    def test_runtime_env_receives_the_binary_the_engine_runs(self, run: _Run) -> None:
        seen: list[Path] = []

        class _Adapter:
            name = "x"

            def runtime_env(self, binary: Path) -> dict[str, str]:
                seen.append(binary)
                return {}

            def target_env(self, target: object, cards: int) -> dict[str, str]:
                return {}

        record_hw.engine_env(_Adapter(), Path("/engine/bin"), ["--memory"])  # type: ignore[arg-type]
        assert seen == [Path("/engine/bin")]

    def test_the_return_code_is_the_recorders(self, run: _Run) -> None:
        run.recorder_code = 1
        assert run.main("tei") == 1

    def test_unknown_arguments_go_to_the_recorder(self, run: _Run) -> None:
        run.main("tei", "--window", "4096")
        assert run.commands[0][-2:] == ["--window", "4096"]

    @pytest.mark.parametrize(
        ("mode", "refusal"),
        [
            ("none", "--backend cuda: the engine lists no device"),
            ("cpu", "--backend cuda: the engine reports cpu"),
            ("vulkan", "--backend cuda: the engine reports vulkan"),
        ],
    )
    def test_a_run_without_a_cuda_device_records_nothing(
        self, run: _Run, monkeypatch: pytest.MonkeyPatch, mode: str, refusal: str
    ) -> None:
        monkeypatch.setenv("FAKE_HW_DEVICE", mode)
        with pytest.raises(SystemExit) as refused:
            run.main("mistral.rs")
        assert refusal in str(refused.value)
        assert run.commands == []
        assert not (run.tmp / "out").exists()

    def test_an_engine_that_exits_is_named(
        self, run: _Run, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("FAKE_HW_DEVICE", "die")
        with pytest.raises(SystemExit, match="exited with 3"):
            run.main("tei")
        assert run.commands == []

    def test_a_pack_of_another_cell_stops_the_run_before_any_server_starts(self, run: _Run) -> None:
        run.installed_backend = "cuda-sm80"
        with pytest.raises(SystemExit, match="linux-x86_64-cuda-sm80, not " + _CELL):
            run.main("tei")
        assert list((run.tmp / "logs").glob("*.log")) == []

    def test_vulkan_host_flag_is_for_llama_on_vulkan(self, run: _Run) -> None:
        with pytest.raises(SystemExit, match=r"llama\.cpp only"):
            run.main("tei", "--as-vulkan-host")
        with pytest.raises(SystemExit, match="vulkan backend"):
            run.main("llama.cpp", "--as-vulkan-host")


class TestRecorderArguments:
    @pytest.mark.parametrize("engine", ["mistral.rs", "tei", "llama.cpp", "ik_llama.cpp"])
    def test_the_embed_size_is_the_size_of_the_embed_model(self, run: _Run, engine: str) -> None:
        assert run.main(engine) == 0
        assert _flag(run.commands[0], "--embed-dim") == "1024"

    def test_every_embed_model_has_a_size(self) -> None:
        for models in record_hw._MODELS.values():
            assert models[WorkerRole.EMBED].repo in record_hw._EMBED_DIMS

    def test_tei_asks_for_the_tei_rerank_wire(self, run: _Run) -> None:
        assert run.main("tei") == 0
        assert _flag(run.commands[0], "--wire") == "tei"

    @pytest.mark.parametrize("engine", ["mistral.rs", "llama.cpp", "ik_llama.cpp"])
    def test_the_other_engines_keep_the_default_wire(self, run: _Run, engine: str) -> None:
        assert run.main(engine) == 0
        assert "--wire" not in run.commands[0]


class TestResultsRow:
    def test_a_good_run_writes_its_row_and_names_the_card_in_the_log(self, run: _Run) -> None:
        assert run.main("mistral.rs") == 0
        row = (
            "| mistral.rs-hw | chat, embed, vision | NVIDIA L4 | pass, 3 of 3 steps "
            f"| mistral.rs 9.9 {_CELL} | `mistral.rs-hw.json` |"
        )
        lines = run.results.read_text(encoding="utf-8").split("\n")
        assert lines.count(row) == 1
        assert lines[lines.index(row) - 1].startswith("| lemonade |")
        log = (run.tmp / "out" / "mistral.rs-hw.log").read_text(encoding="utf-8").split("\n")
        assert log.index("gpu: NVIDIA L4") < log.index("STEP mistral.rs-hw embed ok=True")

    def test_the_row_of_a_name_in_the_table_is_replaced(self, run: _Run) -> None:
        assert run.main("tei") == 0
        text = run.results.read_text(encoding="utf-8")
        assert text.count("| tei-hw |") == 1
        assert "| tei-hw | embed, rerank | NVIDIA L4 | pass, 3 of 3 steps |" in text
        assert "| `tei-hw.json` |\n| lemonade" in text

    def test_the_table_ends_where_it_did_and_the_text_after_it_stays(self, run: _Run) -> None:
        assert run.main("mistral.rs") == 0
        assert run.results.read_text(encoding="utf-8").endswith(
            f"| mistral.rs 9.9 {_CELL} | `mistral.rs-hw.json` |\n\n"
            "**Experimental.** Text after the table.\n"
        )

    def test_a_run_that_fails_a_step_writes_no_row(self, run: _Run) -> None:
        run.recorder_code = 1
        before = run.results.read_text(encoding="utf-8")
        assert run.main("mistral.rs") == 1
        assert run.results.read_text(encoding="utf-8") == before
        assert "gpu:" not in (run.tmp / "out" / "mistral.rs-hw.log").read_text(encoding="utf-8")

    def test_a_host_with_no_cuda_card_needs_the_card_named(
        self, run: _Run, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(runnable, "session_host", lambda: _host(None))
        with pytest.raises(SystemExit, match="--gpu"):
            run.main("tei")
        assert not (run.tmp / "logs").exists()
        monkeypatch.setattr(runnable, "session_host", lambda: _host(_L4))
        assert run.main("tei", "--gpu", "AMD Instinct MI300X") == 0
        assert "| tei-hw | embed, rerank | AMD Instinct MI300X |" in run.results.read_text(
            encoding="utf-8"
        )

    def test_the_card_of_a_vulkan_run_is_the_card_of_the_live_host(
        self, run: _Run, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("FAKE_HW_DEVICE", "vulkan")
        run.installed_backend = "vulkan"
        code = run.main(
            "llama.cpp", "--as-vulkan-host", "--cell", "linux-x86_64-vulkan", backend="vulkan"
        )
        assert code == 0
        assert "| llama.cpp-hw | chat, embed, rerank, vision | NVIDIA L4 |" in (
            run.results.read_text(encoding="utf-8")
        )

    def test_a_missing_results_page_stops_the_run_before_the_install(self, run: _Run) -> None:
        with pytest.raises(SystemExit, match="results page"):
            run.main("tei", "--results-doc", str(run.tmp / "none.md"))
        assert not (run.tmp / "logs").exists()
        assert run.commands == []


_OVMS_CELL = "linux-x86_64-openvino"
_XEON = "Intel(R) Xeon(R) CPU @ 2.80GHz"


class TestOvmsOnTheCpu:
    """OVMS has no pack: the run uses the ovms on PATH and starts it on the CPU."""

    @pytest.fixture(autouse=True)
    def _no_device(self, run: _Run, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("FAKE_HW_DEVICE", "none")
        monkeypatch.setattr(record_hw.cpuinfo, "get_cpu_info", lambda: {"brand_raw": _XEON})
        ovms_module = sys.modules[type(ADAPTERS[EngineName.OVMS]).__module__]
        monkeypatch.setattr(ovms_module, "pack_digest", lambda *args: None)

    def _main(self, run: _Run) -> int:
        return run.main("ovms", "--cell", _OVMS_CELL, "--name", "ovms-cpu", backend="cpu")

    def test_ovms_runs_on_the_cpu_with_the_adapter_command(self, run: _Run) -> None:
        assert self._main(run) == 0
        (command,) = run.commands
        by_role = dict(part.split(": ", 1) for part in _flag(command, "--server-flags").split("; "))
        assert list(by_role) == ["chat", "embed", "rerank", "vision"]
        tasks = {"chat": "text_generation", "embed": "embeddings", "rerank": "rerank"}
        tasks["vision"] = "text_generation"
        for role, line in by_role.items():
            argv = line.split()
            assert argv[0] == str(run.binary)
            assert _flag(argv, "--target_device") == "CPU"
            assert _flag(argv, "--task") == tasks[role]
            assert _flag(argv, "--model_name") == "default_model"
            assert Path(_flag(argv, "--model_path")).parts[-2:] == ("models", f"ovms-{role}")
        ports = [_flag(line.split(), "--rest_port") for line in by_role.values()]
        assert len(set(ports)) == 4
        assert _flag(command, "--url") == f"http://127.0.0.1:{ports[0]}/v3"
        assert _flag(command, "--backend") == "cpu"
        assert _flag(command, "--engine") == "ovms"

    def test_the_servers_of_a_cpu_run_get_the_cpu_target_in_their_environment(
        self, run: _Run, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        tei = type(ADAPTERS[EngineName.TEI])
        monkeypatch.setattr(
            tei,
            "runtime_env",
            lambda _self, binary: {"HW_RUNTIME": "libs", "HW_BINARY": str(binary)},
        )
        monkeypatch.setattr(
            tei, "target_env", lambda _self, target, cards: {"HW_TARGET": target.value}
        )
        monkeypatch.setenv("FAKE_HW_DEVICE", "cpu")
        assert run.main("tei", backend="cpu") == 0
        (log,) = (run.tmp / "logs").glob("tei-embed-*.log")
        assert "env libs cpu" in log.read_text(encoding="utf-8")

    def test_an_engine_with_no_pack_uses_the_binary_on_path_and_skips_the_install(
        self, run: _Run, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def refuse(name: str) -> engine_service.InstalledBuild:
            raise AssertionError(f"installed {name}")

        monkeypatch.setattr(engine_service, "install", refuse)
        assert self._main(run) == 0
        assert _flag(run.commands[0], "--version") == f"ovms 2026.4.1 {_OVMS_CELL}"

    def test_an_engine_with_no_pack_and_no_binary_stops_with_the_install_hint(
        self, run: _Run, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(type(ADAPTERS[EngineName.OVMS]), "user_binary", lambda _self: None)
        with pytest.raises(SystemExit) as refused:
            self._main(run)
        assert str(refused.value) == ADAPTERS[EngineName.OVMS].install_hint
        assert run.commands == []
        assert list((run.tmp / "logs").glob("*.log")) == []

    def test_a_user_binary_of_another_version_stops_the_run(
        self, run: _Run, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("FAKE_HW_VERSION", "OpenVINO Model Server 2025.4.0")
        with pytest.raises(SystemExit, match=re.escape("does not report version 2026.4.1")):
            self._main(run)
        assert run.commands == []
        assert list((run.tmp / "logs").glob("*.log")) == []

    def test_the_cell_of_an_engine_with_no_pack_must_still_match(self, run: _Run) -> None:
        with pytest.raises(SystemExit, match=f"linux-x86_64-openvino, not {_CELL}"):
            run.main("ovms", backend="cpu")
        assert run.commands == []

    def test_ovms_urls_carry_the_v3_prefix_and_the_served_name(self, run: _Run) -> None:
        assert self._main(run) == 0
        (command,) = run.commands
        for flag in ("--url", "--embed-url", "--rerank-url", "--vision-url"):
            assert re.fullmatch(r"http://127\.0\.0\.1:\d+/v3", _flag(command, flag))
        assert _flag(command, "--models") == (
            "chat=default_model,embed=default_model,rerank=default_model,vision=default_model"
        )
        assert _flag(command, "--embed-dim") == "1024"
        assert "--wire" not in command

    def test_the_urls_of_the_other_engines_keep_no_prefix(
        self, run: _Run, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("FAKE_HW_DEVICE", "cuda")
        assert run.main("tei") == 0
        for flag in ("--url", "--rerank-url"):
            assert re.fullmatch(r"http://127\.0\.0\.1:\d+", _flag(run.commands[0], flag))

    def test_a_cpu_run_names_the_cpu_host_in_the_row_and_the_cpu_in_the_log(
        self, run: _Run
    ) -> None:
        assert self._main(run) == 0
        row = (
            "| ovms-cpu | chat, embed, rerank, vision | CPU host | pass, 3 of 3 steps "
            f"| ovms 2026.4.1 {_OVMS_CELL} | `ovms-cpu.json` |"
        )
        assert run.results.read_text(encoding="utf-8").split("\n").count(row) == 1
        log = (run.tmp / "out" / "ovms-cpu.log").read_text(encoding="utf-8").split("\n")
        assert log.index(f"cpu: {_XEON}") < log.index("STEP ovms-cpu embed ok=True")
        assert not [line for line in log if line.startswith("gpu:")]

    def test_a_cpuinfo_with_no_model_name_stops_the_run(
        self, run: _Run, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(record_hw.cpuinfo, "get_cpu_info", lambda: {})
        with pytest.raises(SystemExit, match="names no CPU model"):
            self._main(run)

    def test_the_served_name_is_the_one_the_adapter_serves(self) -> None:
        profile = ADAPTERS[EngineName.OVMS].request_profile(WorkerRole.RERANK)
        assert profile.rerank_model == record_hw._OVMS_SERVED_ID


class TestOvmsPackOnTheCpu:
    """With the real pin, a CPU run of OVMS installs the pack and never reads PATH."""

    def test_a_cpu_run_installs_the_published_pack_and_ignores_the_binary_on_path(
        self, run: _Run, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        ovms = ADAPTERS[EngineName.OVMS]
        monkeypatch.setenv("FAKE_HW_DEVICE", "none")
        monkeypatch.setattr(record_hw.cpuinfo, "get_cpu_info", lambda: {"brand_raw": _XEON})

        def path_read(_self: object) -> Path:
            raise AssertionError("the binary on PATH was read")

        monkeypatch.setattr(type(ovms), "user_binary", path_read)
        run.installed_backend = ovms.pin_record()["backend"]
        code = run.main("ovms", "--cell", _OVMS_CELL, "--name", "ovms-cpu", backend="cpu")
        assert code == 0
        assert run.installs == [EngineName.OVMS]
        (command,) = run.commands
        assert _flag(command, "--version") == f"ovms 9.9 {_OVMS_CELL}"


_DIGEST = "ab" * 32
_PACK_ADAPTERS = [EngineName.OVMS, EngineName.LEMONADE]


class TestPublishedPack:
    """An adapter with a published pack installs it and ignores the binary on PATH."""

    @pytest.fixture(params=_PACK_ADAPTERS)
    def adapter(
        self, request: pytest.FixtureRequest, run: _Run, monkeypatch: pytest.MonkeyPatch
    ) -> Any:
        adapter = ADAPTERS[request.param]
        module = sys.modules[type(adapter).__module__]
        cell = cell_key(runnable.session_host(), adapter.pin_record()["backend"])
        row = {"url": "https://example.test/p.whl", "sha256": _DIGEST, "size": 5, "min_os": "2"}
        monkeypatch.setattr(module, "pack_digest", lambda *args: _DIGEST)
        monkeypatch.setattr(module, "pack_platforms", lambda *args: {cell: row})

        def path_read(_self: object) -> Path:
            raise AssertionError("the binary on PATH was read")

        monkeypatch.setattr(type(adapter), "user_binary", path_read)
        run.installed_backend = adapter.pin_record()["backend"]
        run.cell = cell
        return adapter

    def test_the_published_pack_is_installed_and_its_binary_runs(
        self, run: _Run, adapter: Any
    ) -> None:
        binary, version = record_hw.install_pinned(adapter, run.cell)
        assert run.installs == [adapter.name]
        assert binary == run.binary
        assert version == "9.9"

    def test_a_failed_install_stops_the_run_and_never_falls_back_to_path(
        self, run: _Run, adapter: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def refuse(name: str) -> engine_service.InstalledBuild:
            raise engine_service.EngineRefusedError(f"cannot install {name}")

        monkeypatch.setattr(engine_service, "install", refuse)
        with pytest.raises(engine_service.EngineRefusedError, match="cannot install"):
            record_hw.install_pinned(adapter, run.cell)

    def test_a_pack_for_another_cell_stops_the_run(self, run: _Run, adapter: Any) -> None:
        with pytest.raises(SystemExit, match="not linux-x86_64-nothing"):
            record_hw.install_pinned(adapter, "linux-x86_64-nothing")


class TestIrFetch:
    @pytest.mark.parametrize(
        ("name", "is_ir"),
        [
            ("openvino_model.bin", True),
            ("openvino_language_model.bin", True),
            ("openvino_model.xml", False),
            ("model.bin", False),
            ("Qwen3-1.7B-Q8_0.gguf", False),
        ],
    )
    def test_the_weights_of_an_ir_folder_are_told_by_name(self, name: str, is_ir: bool) -> None:
        assert record_cpu_compare._is_ir_weights(name) is is_ir

    def test_an_ir_model_fetches_the_top_files_of_its_repo_and_checks_the_weights(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        listed = [
            "config.json",
            "openvino_model.bin",
            "openvino_tokenizer.xml",
            "1_Pooling/config.json",
            "other/deep.bin",
        ]
        fetched: list[str] = []

        def download(url: str, dest: Path) -> None:
            fetched.append(url.split("/resolve/main/")[1])
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(b"weights")

        monkeypatch.setattr(record_cpu_compare, "_repo_files", lambda repo: listed)
        monkeypatch.setattr(record_cpu_compare, "_download", download)
        digest = hashlib.sha256(b"weights").hexdigest()
        model = Model("ir", "OpenVINO/x-ov", "openvino_model.bin", digest, "INT4", 1)
        path = record_cpu_compare._fetch(model, tmp_path)
        assert path == tmp_path / "ir" / "openvino_model.bin"
        assert sorted(fetched) == sorted(listed[:4])
        wrong = Model("ir", "OpenVINO/x-ov", "openvino_model.bin", "0" * 64, "INT4", 1)
        with pytest.raises(SystemExit, match="the record states"):
            record_cpu_compare._fetch(wrong, tmp_path)


def test_the_documented_setup_installs_the_providers_extra() -> None:
    page = Path(record_hw.__file__).parents[2] / "docs" / "engine-integration.md"
    assert "uv sync --python 3.13 --extra providers" in page.read_text(encoding="utf-8")


class TestCpuHost:
    def test_a_cuda_card_gets_the_cpu_pack_when_presented_as_a_cpu_host(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        live = _host(_L4)
        monkeypatch.setattr(runnable, "session_host", lambda: live)
        assert pack_backend(live) == "cuda"
        assert pack_backend(record_hw.cpu_host()) == "cpu"

    @pytest.mark.parametrize(("backend", "pack"), [("cpu", "cpu"), ("cuda", "cuda")])
    def test_the_install_of_a_cpu_run_sees_a_cpu_host_and_a_gpu_run_sees_the_live_host(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, backend: str, pack: str
    ) -> None:
        live = _host(_L4)
        monkeypatch.setattr(runnable, "detect", lambda: live)
        runnable.refresh_session_host()
        seen: list[str] = []

        def install(adapter: object, cell: str) -> None:
            seen.append(pack_backend(runnable.session_host()))
            raise SystemExit("stop at the install")

        monkeypatch.setattr(record_hw, "install_pinned", install)
        results = tmp_path / "engine-results.md"
        results.write_text(_RESULTS_PAGE, encoding="utf-8")
        argv = ["--engine", "llama.cpp", "--cell", _CELL, "--backend", backend, "--name", "x"]
        argv += ["--models", str(tmp_path / "m"), "--logs", str(tmp_path / "l")]
        with pytest.raises(SystemExit, match="stop at the install"):
            record_hw.main([*argv, "--results-doc", str(results)])
        assert seen == [pack]


class TestVulkanHost:
    def test_a_cuda_card_gets_the_cuda_pack_unless_presented_as_vulkan(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        live = _host(_L4)
        monkeypatch.setattr(runnable, "session_host", lambda: live)
        assert pack_backend(live) == "cuda"
        assert pack_backend(record_hw.vulkan_host()) == "vulkan"

    def test_the_session_host_is_the_vulkan_host_inside_the_block_only(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        live = _host(_L4)
        monkeypatch.setattr(runnable, "detect", lambda: live)
        runnable.refresh_session_host()
        with record_hw.presented_as(record_hw.vulkan_host()):
            assert runnable.session_host().gpus == ()
        assert runnable.session_host().gpus == live.gpus
        with record_hw.presented_as(None):
            assert runnable.session_host().gpus == live.gpus
