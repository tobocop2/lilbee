"""Record a managed engine on a GPU or a CPU, from the pack install to the recording.

    python -m tests.conformance.record_hw --engine tei --cell linux-x86_64-cuda-sm75 \\
        --backend cuda --name tei-cuda-sm75 --models /var/tmp/models --logs /var/tmp/logs

The run installs the pinned pack, stops if the pack is not the build of --cell, and starts
one server for each role of the engine with the adapter's own command line on the GPU, or on
the CPU for --backend cpu. An engine with no published pack runs the binary on PATH, which
must be the pinned version. It checks that every server reports a device of --backend, then runs
tests.conformance.record_presets with --strict against them and stops the servers. Without
a device of --backend, no recording is written. A recording with every step passed gets its
row in the results page and the name of the card or the CPU in its log. Arguments that this
tool does not know go to the recorder.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Iterator, Mapping
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from pathlib import Path
from typing import IO, cast
from unittest import mock

import cpuinfo
import psutil

from lilbee.app import engine_service
from lilbee.catalog import runnable
from lilbee.providers.engine_params import resolve_n_gpu_layers
from lilbee.providers.fleet.engine_manifest import cell_key
from lilbee.providers.fleet.engines.base import (
    PORT_SLOT,
    EngineAdapter,
    EngineName,
    LaunchRequest,
    UserInstalled,
)
from lilbee.providers.fleet.engines.choice import ADAPTERS, NoPublishedPackError, pin_lock
from lilbee.providers.fleet.gpu_select import PCIVendorID
from lilbee.providers.fleet.host_caps import HostCaps
from lilbee.providers.fleet.readback import MEMORY_FLAG, load_report_env
from lilbee.providers.roles import RerankMode, RoleTarget, WorkerRole
from tests.conformance import record_presets
from tests.conformance.record_cpu_compare import (
    _ENGINE_MODELS,
    _MMPROJ,
    _ORACLE_MODELS,
    Model,
)
from tests.conformance.record_cpu_compare import _fetch as fetch_model
from tests.conformance.stop_procs import STOP_GRACE_S

_BACKENDS = ("cuda", "vulkan", "rocm", "metal", "cpu")
_HEALTH_SECONDS = 1200
_POLL_SECONDS = 2
_VERSION_SECONDS = 60
_MISTRAL_SERVED_ID = "default"
_OVMS_SERVED_ID = "default_model"
_VULKAN_BACKEND = "vulkan"
_CPU_BACKEND = "cpu"
_CPU_HOST = "CPU host"
_TABLE_HEAD = "| Recording | Roles |"

# The cross-encoder of the TEI record in the CPU comparison.
_RERANK_MODEL = Model(
    "bge-reranker-v2-m3",
    "BAAI/bge-reranker-v2-m3",
    "model.safetensors",
    "d9e3e081faff1eefb84019509b2f5558fd74c1a05a2c7db22f74174fcedb5286",
    "F32",
    16384,
)

# The roles each engine records, in the order the servers start. The first role holds --url.
_TEI_MODELS = {
    WorkerRole.EMBED: _ENGINE_MODELS[WorkerRole.EMBED],
    WorkerRole.RERANK: _RERANK_MODEL,
}
# The OpenVINO IR models of OVMS, from the OpenVINO organisation of the hub. The sha256 is
# that of the main weights file; the run also fetches the small files at the top of each repo.
_OVMS_MODELS = {
    WorkerRole.CHAT: Model(
        "ovms-chat",
        "OpenVINO/Qwen3-1.7B-int4-ov",
        "openvino_model.bin",
        "2f15d719cab2e475444ff84d77d432ecf757e0ec5b93dc1b48710802f96ef34f",
        "INT4",
        16384,
    ),
    WorkerRole.EMBED: Model(
        "ovms-embed",
        "OpenVINO/Qwen3-Embedding-0.6B-int8-ov",
        "openvino_model.bin",
        "b88066b1898f5e74eb31fe87578f10ab3d01709765a09bd8c4ea4fe256f62bb4",
        "INT8",
        16384,
    ),
    WorkerRole.RERANK: Model(
        "ovms-rerank",
        "OpenVINO/bge-reranker-base-int8-ov",
        "openvino_model.bin",
        "1d691ae0c9415fdbb20cb98d18d7d26d431e51107e661eb75f1f56fde8e5a37a",
        "INT8",
        512,
    ),
    WorkerRole.VISION: Model(
        "ovms-vision",
        "OpenVINO/Qwen3-VL-2B-Instruct-int4-ov",
        "openvino_language_model.bin",
        "ba201ba015461156b2a07e8656f347f4fbb4ead5eca41e0f8718a62a22b240f6",
        "INT4",
        8192,
    ),
}
_MODELS: Mapping[EngineName, Mapping[WorkerRole, Model]] = {
    EngineName.MISTRAL: _ENGINE_MODELS,
    EngineName.TEI: _TEI_MODELS,
    EngineName.OVMS: _OVMS_MODELS,
    EngineName.LLAMA: _ORACLE_MODELS,
    EngineName.IK_LLAMA: {
        role: _ORACLE_MODELS[role] for role in (WorkerRole.CHAT, WorkerRole.EMBED)
    },
}
# The vector size of each embed model, by its Hugging Face repo; the embed step checks it.
_EMBED_DIMS = {
    "Qwen/Qwen3-Embedding-0.6B": 1024,
    "Qwen/Qwen3-Embedding-0.6B-GGUF": 1024,
    "OpenVINO/Qwen3-Embedding-0.6B-int8-ov": 1024,
}
# The rerank wire of an engine that does not answer /v1/rerank. TEI answers /rerank.
_WIRES = {EngineName.TEI: "tei"}
# The routes of OVMS sit under /v3, and it answers /v3/v1/... as well as /v3/....
_URL_PREFIXES = {EngineName.OVMS: "/v3"}
# The ready route of an engine whose server has no /health.
_HEALTH_PATHS = {EngineName.OVMS: "/v2/health/ready"}
_URL_FLAGS = {
    WorkerRole.EMBED: "--embed-url",
    WorkerRole.VISION: "--vision-url",
    WorkerRole.RERANK: "--rerank-url",
}


@dataclass(frozen=True)
class Part:
    """One server of the run: a role, its model on disk and the id it answers to."""

    role: WorkerRole
    model: Model
    path: Path
    served: str


@dataclass
class Running:
    """A started server: its address, its log, and the command that started it."""

    part: Part
    url: str
    log: Path
    argv: list[str]
    proc: subprocess.Popen[bytes]
    health: str = "/health"


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n")[0] if __doc__ else None, allow_abbrev=False
    )
    parser.add_argument("--engine", required=True, choices=[n.value for n in _MODELS])
    parser.add_argument(
        "--cell", required=True, help="The cell the pack must be, as in coverage.json."
    )
    parser.add_argument("--backend", required=True, choices=_BACKENDS)
    parser.add_argument("--name", required=True, help="Recording name, such as tei-cuda-sm75.")
    parser.add_argument("--models", type=Path, required=True, help="Folder of the model files.")
    parser.add_argument("--logs", type=Path, required=True, help="Folder of the engine logs.")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("tests/conformance/fixtures/engines"),
        help="Folder that receives <name>.json and <name>.log.",
    )
    parser.add_argument(
        "--results-doc",
        type=Path,
        default=Path("docs/engine-results.md"),
        help="The results page that receives the row of a good recording.",
    )
    parser.add_argument(
        "--gpu",
        default="",
        help="Name of the card for the row; the default is the first NVIDIA card of the host.",
    )
    parser.add_argument(
        "--as-vulkan-host",
        action="store_true",
        help="Install the Vulkan pack of llama.cpp on a host whose card has a CUDA pack.",
    )
    return parser


def vulkan_host() -> HostCaps:
    """The live host as a Vulkan-only machine: no CUDA card, a Vulkan loader, an AMD display."""
    host = runnable.session_host()
    return dataclasses.replace(
        host,
        gpus=(),
        amd_gfx=(),
        vulkan_loader=True,
        display_vendors=frozenset({PCIVendorID.AMD}),
    )


def cpu_host() -> HostCaps:
    """The live host with no GPU and no Vulkan loader, so that it installs the CPU pack."""
    host = runnable.session_host()
    return dataclasses.replace(
        host, gpus=(), amd_gfx=(), vulkan_loader=False, display_vendors=frozenset()
    )


@contextmanager
def presented_as(host: HostCaps | None) -> Iterator[None]:
    """Make *host* the session host while the block runs; ``None`` keeps the live host."""
    if host is None:
        yield
        return
    try:
        with mock.patch.object(runnable, "detect", lambda: host):
            runnable.refresh_session_host()
            yield
    finally:
        runnable.refresh_session_host()


def install_pinned(adapter: EngineAdapter, cell: str) -> tuple[Path, str]:
    """Install the pack of *adapter*; stop unless it is the build of *cell*.

    An engine with a published pack installs it and runs its binary; a failed install stops
    the run. An engine with no published pack runs the binary on PATH, which must be the
    pinned version. Returns the server binary and the build version.
    """
    if isinstance(adapter, UserInstalled) and not _pack_published(adapter):
        pin = adapter.pin_record()
        binary = _user_binary(adapter, pin["version"])
        version, backend = pin["version"], pin["backend"]
    else:
        build = engine_service.install(adapter.name)
        binary, version, backend = adapter.binary(), build.version, build.backend
    found = cell_key(runnable.session_host(), backend)
    if found != cell:
        raise SystemExit(
            f"the install of {adapter.name} chose {found}, not {cell}: "
            "this host does not run that cell, so nothing is recorded"
        )
    return binary, version


def _pack_published(adapter: EngineAdapter) -> bool:
    """Whether the pin of *adapter* has a pack for the live host, as ``engine install`` asks."""
    try:
        pin_lock(adapter.pin_record())
    except NoPublishedPackError:
        return False
    return True


def _user_binary(adapter: EngineAdapter, version: str) -> Path:
    """The binary of *adapter* on PATH; SystemExit unless it reports *version*."""
    user = cast(UserInstalled, adapter)
    binary = user.user_binary()
    if binary is None:
        raise SystemExit(user.install_hint)
    env = {**os.environ, **adapter.runtime_env(binary)}
    shown = subprocess.run(
        [str(binary), "--version"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=env,
        timeout=_VERSION_SECONDS,
        check=False,
    )
    if version not in shown.stdout + shown.stderr:
        raise SystemExit(
            f"{binary} does not report version {version}: install {adapter.name} {version}"
        )
    return binary


def _target(backend: str) -> RoleTarget:
    """The device the servers run on: the CPU for the cpu backend, else the GPU."""
    return RoleTarget.CPU if backend == _CPU_BACKEND else RoleTarget.GPU


def launch_argv(
    adapter: EngineAdapter,
    part: Part,
    binary: Path,
    mmproj: Path | None,
    port: int,
    target: RoleTarget = RoleTarget.GPU,
) -> list[str]:
    """The command line that lilbee starts *part* with on *target*, with *port* in place."""
    spec = adapter.role_spec(part.role, RerankMode.CROSS_ENCODER, None)
    model_path = part.path if part.path.suffix == ".gguf" else part.path.parent
    request = LaunchRequest(
        binary=binary,
        model_path=model_path,
        devices=(0,),
        n_gpu_layers=resolve_n_gpu_layers(embedding=True),
        slots=1,
        ctx_per_slot=part.model.context,
        mmproj=mmproj,
        memory_endpoint=adapter.check_readback(binary),
        target=target,
    )
    argv = adapter.launch_argv(spec, request)
    if PORT_SLOT in argv:
        argv = [str(port) if arg == PORT_SLOT else arg for arg in argv]
    else:
        argv += ["--port", str(port)]
    if adapter.name in (EngineName.LLAMA, EngineName.IK_LLAMA):
        argv += ["--alias", part.served]
    return argv


def _parts(engine: EngineName, models: Path) -> list[Part]:
    parts: list[Part] = []
    for role, model in _MODELS[engine].items():
        served = {
            EngineName.MISTRAL: _MISTRAL_SERVED_ID,
            EngineName.OVMS: _OVMS_SERVED_ID,
            EngineName.TEI: model.folder,
        }.get(engine, Path(model.file).stem)
        parts.append(Part(role, model, fetch_model(model, models), served))
    return parts


def engine_env(
    adapter: EngineAdapter, binary: Path, argv: list[str], target: RoleTarget = RoleTarget.GPU
) -> dict[str, str]:
    """The environment of one engine server.

    An engine launched without ``--memory`` has no ``/memory`` route, so the recorder reads its
    device from the engine log. That log names the device only at the load-report verbosity.
    """
    env = {**os.environ, **adapter.runtime_env(binary), **adapter.target_env(target, 1)}
    if MEMORY_FLAG not in argv:
        env.update(load_report_env())
    return env


def _start(
    adapter: EngineAdapter,
    part: Part,
    binary: Path,
    mmproj: Path | None,
    port: int,
    logs: Path,
    target: RoleTarget,
) -> Running:
    argv = launch_argv(adapter, part, binary, mmproj, port, target)
    log = logs / f"{adapter.name}-{part.role.value}-{port}.log"
    env = engine_env(adapter, binary, argv, target)
    print("start", " ".join(argv), flush=True)
    handle: IO[bytes] = log.open("wb")
    try:
        proc = subprocess.Popen(argv, stdout=handle, stderr=subprocess.STDOUT, env=env)
    finally:
        handle.close()
    health = _HEALTH_PATHS.get(adapter.name, "/health")
    return Running(part, f"http://127.0.0.1:{port}", log, argv, proc, health)


def _free_ports(count: int) -> list[int]:
    """Ports the OS picked, all held open until every one is chosen so none repeats."""
    socks = [socket.socket() for _ in range(count)]
    try:
        for sock in socks:
            sock.bind(("127.0.0.1", 0))
        return [int(sock.getsockname()[1]) for sock in socks]
    finally:
        for sock in socks:
            sock.close()


def _wait(server: Running) -> None:
    for _ in range(_HEALTH_SECONDS // _POLL_SECONDS):
        if server.proc.poll() is not None:
            raise SystemExit(
                f"the {server.part.role} server exited with {server.proc.returncode}; "
                f"see {server.log}"
            )
        try:
            with urllib.request.urlopen(server.url + server.health, timeout=3):  # noqa: S310  a local http URL
                return
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            time.sleep(_POLL_SECONDS)
    raise SystemExit(f"the {server.part.role} server at {server.url} did not answer /health")


def _stop(servers: list[Running]) -> None:
    """End each server and every process it started, children first, then kill what is left.

    An engine may start through a launcher (a ``.cmd`` file on Windows), and ending the launcher
    alone leaves the engine serving.
    """
    tree: list[psutil.Process] = []
    for server in servers:
        with suppress(psutil.NoSuchProcess):
            parent = psutil.Process(server.proc.pid)
            tree += [*parent.children(recursive=True), parent]
    for process in tree:
        with suppress(psutil.NoSuchProcess):
            process.terminate()
    _gone, alive = psutil.wait_procs(tree, timeout=STOP_GRACE_S)
    for process in alive:
        with suppress(psutil.NoSuchProcess):
            process.kill()
    for server in servers:
        server.proc.wait()


def require_device(server: Running, backend: str) -> list[str]:
    """The device labels of *server*; SystemExit unless they name *backend*."""
    devices, _source = record_presets.device_evidence(server.url, None, server.log)
    reported = record_presets.reported_backend(devices)
    record_presets.check_backend(backend, reported)
    return devices


def recorder_command(
    args: argparse.Namespace, version: str, servers: list[Running], extra: list[str]
) -> list[str]:
    """The record_presets command for the started servers."""
    first = servers[0]
    prefix = _URL_PREFIXES.get(EngineName(args.engine), "")
    command = [
        sys.executable,
        "-m",
        "tests.conformance.record_presets",
        "--strict",
        "--engine",
        args.engine,
        "--backend",
        args.backend,
        "--server",
        args.name,
        "--version",
        version,
        "--url",
        first.url + prefix,
        "--roles",
        ",".join(s.part.role.value for s in servers),
        "--models",
        ",".join(f"{s.part.role.value}={s.part.served}" for s in servers),
        "--engine-log",
        str(first.log),
        "--server-flags",
        "; ".join(f"{s.part.role.value}: {' '.join(s.argv)}" for s in servers),
        "--out",
        str(args.out_dir / f"{args.name}.json"),
    ]
    for server in servers:
        if server.part.role is WorkerRole.EMBED:
            command += ["--embed-dim", str(_EMBED_DIMS[server.part.model.repo])]
    if wire := _WIRES.get(EngineName(args.engine)):
        command += ["--wire", wire]
    for server in servers[1:]:
        command += [_URL_FLAGS[server.part.role], server.url + prefix]
    return [*command, *extra]


def cpu_model() -> str:
    """The brand of the CPU, as py-cpuinfo reads it on Linux and on Windows."""
    brand = cpuinfo.get_cpu_info().get("brand_raw")
    if not brand:
        raise SystemExit("py-cpuinfo names no CPU model")
    return str(brand)


def card_name(args: argparse.Namespace) -> str:
    """The machine of the row: --gpu, else the CPU host, else the first NVIDIA card of the host."""
    if args.gpu:
        return str(args.gpu)
    if args.backend == _CPU_BACKEND:
        return _CPU_HOST
    gpus = runnable.session_host().gpus
    if not gpus:
        raise SystemExit("this host lists no NVIDIA card: name the card with --gpu")
    return gpus[0].name


def record_row(args: argparse.Namespace, card: str) -> None:
    """Name the card, or the CPU, in the log of the recording and put its row in the results page.

    A row of the same name, such as a "not recorded" row, is replaced; any other row is new
    and goes at the end of the table. The row says what the recording holds, as the tests of
    the page check.
    """
    out = args.out_dir / f"{args.name}.json"
    doc = json.loads(out.read_text(encoding="utf-8"))
    steps = len(doc["results"])
    row = (
        f"| {args.name} | {', '.join(doc['roles'])} | {card} | pass, {steps} of {steps} steps "
        f"| {doc['version']} | `{out.name}` |"
    )
    log = out.with_suffix(".log")
    log_lines = log.read_text(encoding="utf-8").split("\n")
    first_step = next(n for n, line in enumerate(log_lines) if line.startswith("STEP "))
    device = f"cpu: {cpu_model()}" if args.backend == _CPU_BACKEND else f"gpu: {card}"
    log_lines.insert(first_step, device)
    log.write_text("\n".join(log_lines), encoding="utf-8")
    lines = args.results_doc.read_text(encoding="utf-8").split("\n")
    start = next(n for n, line in enumerate(lines) if line.startswith(_TABLE_HEAD)) + 2
    end = start
    while lines[end].startswith("|"):
        end += 1
    mine = f"| {args.name} |"
    held = [n for n in range(start, end) if lines[n].startswith(mine)]
    if held:
        lines[held[0]] = row
    else:
        lines.insert(end, row)
    args.results_doc.write_text("\n".join(lines), encoding="utf-8")


def run(args: argparse.Namespace, extra: list[str]) -> int:
    """Install, start, check the devices, record and stop; the return code is the recorder's.

    A recording with every step passed gets its row in the results page; any other keeps no row.
    """
    adapter = ADAPTERS[EngineName(args.engine)]
    if not args.results_doc.is_file():
        raise SystemExit(
            f"the results page {args.results_doc} is missing: "
            "run from the repo root or pass --results-doc"
        )
    card = card_name(args)
    args.logs.mkdir(parents=True, exist_ok=True)
    host = vulkan_host() if args.as_vulkan_host else None
    if args.backend == _CPU_BACKEND:
        host = cpu_host()
    with presented_as(host):
        binary, version = install_pinned(adapter, args.cell)
        parts = _parts(adapter.name, args.models)
        mmproj = fetch_model(_MMPROJ, args.models) if adapter.name is EngineName.LLAMA else None
        servers: list[Running] = []
        try:
            for port, part in zip(_free_ports(len(parts)), parts, strict=True):
                vision = mmproj if part.role is WorkerRole.VISION else None
                target = _target(args.backend)
                servers.append(_start(adapter, part, binary, vision, port, args.logs, target))
            for server in servers:
                _wait(server)
            for server in servers:
                print(f"{server.part.role}: {','.join(require_device(server, args.backend))}")
            label = f"{adapter.name} {version} {args.cell}"
            command = recorder_command(args, label, servers, extra)
            code = subprocess.call(command)
            if code == 0:
                record_row(args, card)
            return code
        finally:
            _stop(servers)


def main(argv: list[str] | None = None) -> int:
    """Parse the command line and run; unknown arguments go to the recorder."""
    args, extra = _parser().parse_known_args(argv)
    if args.as_vulkan_host and args.engine != EngineName.LLAMA:
        raise SystemExit("--as-vulkan-host applies to llama.cpp only")
    if args.as_vulkan_host and args.backend != _VULKAN_BACKEND:
        raise SystemExit("--as-vulkan-host records the vulkan backend")
    return run(args, extra)


if __name__ == "__main__":
    raise SystemExit(main())
