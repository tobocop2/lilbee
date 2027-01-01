"""Record a preset check against a running server: python -m tests.conformance.record_presets."""

from __future__ import annotations

import argparse
import json
import os
import platform
import re
import socket
import subprocess
import sys
import tempfile
import time
import urllib.parse
import urllib.request
from collections.abc import Collection
from enum import StrEnum
from pathlib import Path
from typing import Any

import psutil
from tools.qa.engine_demo.scrub import scrub_recording

from lilbee.providers.fleet import readback
from lilbee.providers.fleet.engines.base import EngineName
from lilbee.providers.fleet.readback import (
    DeviceEvidence,
    DeviceUse,
    _is_host_device,
    log_evidence,
    memory_evidence,
    merge_evidence,
    parse_memory_rows,
)
from tests.conformance.preset_check import (
    Outcome,
    Setup,
    configured,
    fixture_json,
    recording,
    run_steps,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server", required=True)
    parser.add_argument("--version", required=True)
    parser.add_argument("--url", required=True)
    parser.add_argument(
        "--token-env",
        default="",
        help="Name of the environment variable that holds the bearer token for --url.",
    )
    parser.add_argument(
        "--embed-url",
        default="",
        help="Server for /v1/embeddings when --url has no such route, such as the engine proxy.",
    )
    parser.add_argument(
        "--vision-url",
        default="",
        help="Server for chat requests that carry an image, such as the proxy of the vision role.",
    )
    parser.add_argument(
        "--rerank-url",
        default="",
        help="Server for /v1/rerank when --url has no such route, such as a rerank proxy.",
    )
    parser.add_argument("--roles", required=True, help="Comma-separated roles of the server.")
    parser.add_argument("--models", required=True, help="Model ids by role: chat=ID,embed=ID.")
    parser.add_argument("--wire", default="v1")
    parser.add_argument("--embed-dim", type=int, default=0, help="Vector size of the embed model.")
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Run the strict steps and the named step; every engine recording sets it.",
    )
    parser.add_argument(
        "--window",
        type=int,
        default=0,
        help="Window the engine serves, for a server that has no overflow check of its own.",
    )
    parser.add_argument(
        "--engine",
        default="",
        choices=["", *(name.value for name in EngineName)],
        help="Managed engine behind --url, whose request rules the JSON steps apply.",
    )
    parser.add_argument(
        "--reasoning-tokens",
        type=int,
        default=0,
        help="Most tokens the reasoning step lets the model write, for a slow engine.",
    )
    parser.add_argument("--backend", default="cpu", help="Backend of the run: cpu, cuda, metal.")
    parser.add_argument(
        "--device-url",
        default="",
        help="Server whose /memory reply lists the devices, when --url is a proxy without it.",
    )
    parser.add_argument(
        "--engine-log",
        type=Path,
        help="Startup output of the engine, for an engine whose server has no /memory route.",
    )
    parser.add_argument("--front", default="", help="Proxy in front of the server, if any.")
    parser.add_argument(
        "--server-flags",
        default="",
        help="Flags the server was started with, saved in the log so a later run can repeat them.",
    )
    parser.add_argument("--out", required=True, type=Path)
    return parser


def setup_from(args: argparse.Namespace) -> Setup:
    models = dict(pair.split("=", 1) for pair in args.models.split(","))
    return Setup(
        tuple(args.roles.split(",")),
        models,
        args.wire,
        args.embed_dim,
        args.strict,
        args.server,
        args.window,
        args.engine,
        args.reasoning_tokens,
    )


_LOOPBACK = frozenset({"127.0.0.1", "localhost", "::1"})
_NO_REPORT = "none"
_CPU = "cpu"
_PROBE_TIMEOUT_S = 10
_OPEN_FILES_SCRIPT = Path(__file__).with_name("open_files.py")
_OPEN_FILES_LIMIT_S = 15.0
_OPEN_FILES_TRIES = 3
# All lookups for one log together, below the 60 s limit of a test.
_OPEN_FILES_BUDGET_S = 40.0
_OPEN_FILES_TOO_SLOW = (
    "the lookup of open files passed its time limit; record again when the computer is less busy"
)
# The word a device label starts with ("CUDA0", "MTL0", "Vulkan1") and the backend it names.
_LABEL_BACKENDS = {
    "cuda": "cuda",
    "mtl": "metal",
    "metal": "metal",
    "vulkan": "vulkan",
    "rocm": "rocm",
    "hip": "rocm",
    "sycl": "sycl",
    "openvino": "openvino",
}


class DeviceSource(StrEnum):
    """Where the recorder read the devices of a run."""

    MEMORY = "memory"
    ENGINE_LOG = "engine-log"
    NONE = "none"


def memory_payload(url: str, token: str | None) -> object:
    """The ``/memory`` reply of the engine at *url*, or None when it gives none."""
    # S310: the URL is the engine address the operator passes on the command line, never a reply.
    request = urllib.request.Request(url.rstrip("/") + "/memory")  # noqa: S310
    if token:
        request.add_header("Authorization", f"Bearer {token}")
    try:
        with urllib.request.urlopen(request, timeout=_PROBE_TIMEOUT_S) as resp:  # noqa: S310
            return json.loads(resp.read())
    except (OSError, ValueError):
        return None


def reported_devices(url: str, token: str | None) -> list[str]:
    """The device labels in the ``/memory`` reply of the engine at *url*; empty if none."""
    rows = parse_memory_rows(memory_payload(url, token))
    return sorted(label for label, size in rows.items() if size > 0)


def require_engine_output(url: str, path: Path) -> None:
    """Stop unless *path* is a file that the local engine listening at *url* holds open.

    A log that the operator wrote or copied proves nothing. The engine writes its startup output to
    a file it holds open, and the recorder reads that fact from the process table.
    """
    parsed = urllib.parse.urlparse(url)
    if parsed.hostname not in _LOOPBACK or parsed.port is None:
        raise SystemExit(f"--engine-log {path}: the engine at {url} is not a local port")
    try:
        pids = {
            conn.pid
            for conn in psutil.net_connections(kind="tcp")
            if _listens_on(conn, parsed.port) and conn.pid
        }
    except psutil.AccessDenied:
        pids = _own_listeners(parsed.port)
        if not pids:
            raise SystemExit(f"--engine-log {path}: the process table is not readable") from None
    try:
        held = _holds_open(pids, path)
    except _NoFileListError as exc:
        raise SystemExit(
            f"--engine-log {path}: the open files of the engine at {url} could not be listed: {exc}"
        ) from exc
    if not held:
        raise SystemExit(
            f"--engine-log {path}: the engine at {url} does not hold this file open, "
            "so it is not the output of that engine"
        )


def _listens_on(conn: Any, port: int) -> bool:
    """Whether the socket *conn* listens on the TCP *port*."""
    return bool(conn.status == psutil.CONN_LISTEN and conn.laddr and conn.laddr.port == port)


def _own_listeners(port: int) -> set[int]:
    """The processes that list a socket listening on *port*, asked one process at a time.

    macOS lists every socket only to root, but a process lists its own sockets to its user.
    A process that refuses or exits is skipped.
    """
    pids: set[int] = set()
    for proc in psutil.process_iter():
        try:
            if any(_listens_on(conn, port) for conn in proc.net_connections(kind="tcp")):
                pids.add(proc.pid)
        except psutil.Error:
            continue
    return pids


class _NoFileListError(Exception):
    """No answer about the open files of a process; the text is the reason."""


def _open_files(pid: int, limit_s: float) -> list[str]:
    """The files that process *pid* holds open, listed by a child process within *limit_s*.

    On Windows psutil kills a thread of its own process for each handle that is slow to name. That
    can block the process for good, so the lookup runs in a child with a time limit.
    """
    if limit_s <= 0:
        raise _NoFileListError(_OPEN_FILES_TOO_SLOW)
    command = [sys.executable, "-P", str(_OPEN_FILES_SCRIPT), str(pid)]
    try:
        done = subprocess.run(command, capture_output=True, timeout=limit_s)
    except subprocess.TimeoutExpired as exc:
        raise _NoFileListError(_OPEN_FILES_TOO_SLOW) from exc
    except OSError as exc:
        raise _NoFileListError(str(exc)) from exc
    return _file_list(done.stdout, done.stderr)


def _file_list(out: bytes, err: bytes) -> list[str]:
    """The JSON list of names in *out*; else an error with the last line of *err*."""
    try:
        listed = json.loads(out)
    except ValueError:
        listed = None
    # A child that fails can print any text, and samefile reads a number as a file descriptor.
    if isinstance(listed, list) and all(isinstance(name, str) for name in listed):
        return listed
    last_line = "".join(err.decode(errors="replace").splitlines()[-1:])
    raise _NoFileListError(last_line or "the lookup printed no list of files")


def _is_file(listed: str, path: Path) -> bool:
    """Whether *listed* names the file at *path*; False when either is gone."""
    try:
        return os.path.samefile(listed, path)
    except OSError:
        return False


def _holds_open(pids: Collection[int], path: Path) -> bool:
    """Whether one of the processes *pids* has *path* open.

    On Windows a lookup can miss an open file, so a file that is not listed is looked up again.
    A file that no list names is an error when one of the lookups gave no list.
    """
    end = time.monotonic() + _OPEN_FILES_BUDGET_S
    failure: _NoFileListError | None = None
    for pid in [*pids] * _OPEN_FILES_TRIES:
        try:
            names = _open_files(pid, min(_OPEN_FILES_LIMIT_S, end - time.monotonic()))
        except _NoFileListError as exc:
            failure = failure or exc
            continue
        if any(_is_file(name, path) for name in names):
            return True
    if failure is not None:
        raise failure
    return False


def engine_log_text(path: Path) -> str:
    """The text of the engine output at *path*; SystemExit if unreadable."""
    try:
        return path.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        raise SystemExit(f"--engine-log {path}: {exc.strerror}") from exc


def logged_devices(path: Path) -> list[str]:
    """The device labels that the startup lines in *path* name; SystemExit if unreadable."""
    return readback.logged_devices(engine_log_text(path))


def run_evidence(url: str, token: str | None, engine_log: Path | None) -> DeviceEvidence:
    """Where the engine put the weights, read the way the product reads it."""
    logged = log_evidence(engine_log_text(engine_log) if engine_log else "")
    return merge_evidence(logged, memory_evidence(memory_payload(url, token)))


def check_device_use(asked: str, evidence: DeviceEvidence) -> None:
    """SystemExit for a GPU record whose evidence does not put weights on a GPU."""
    if asked != _CPU and evidence.use in (DeviceUse.CPU, DeviceUse.UNKNOWN):
        raise SystemExit(
            f"--backend {asked}: the device evidence says {evidence.use}, "
            f"so the run is not shown to use {asked}"
        )


def device_evidence(
    url: str, token: str | None, engine_log: Path | None
) -> tuple[list[str], DeviceSource]:
    """The device labels of the run and where they came from; the engine reply wins over the log."""
    if engine_log:
        require_engine_output(url, engine_log)
    from_log = logged_devices(engine_log) if engine_log else []
    from_reply = reported_devices(url, token)
    if from_reply and from_log and reported_backend(from_reply) != reported_backend(from_log):
        raise SystemExit(
            f"--engine-log {engine_log}: the log names {reported_backend(from_log)}, "
            f"the engine reply names {reported_backend(from_reply)}"
        )
    if from_reply:
        return from_reply, DeviceSource.MEMORY
    if from_log:
        return from_log, DeviceSource.ENGINE_LOG
    return [], DeviceSource.NONE


def reported_backend(devices: list[str]) -> str:
    """The backend of the device labels that hold GPU memory; cpu when only host rows remain."""
    gpus: set[str] = set()
    for label in devices:
        if _is_host_device(label):
            continue
        word = re.match(r"[A-Za-z]+", label)
        key = word.group().lower() if word else label.lower()
        gpus.add(_LABEL_BACKENDS.get(key, key))
    if gpus:
        return "+".join(sorted(gpus))
    return _CPU if devices else _NO_REPORT


def check_backend(asked: str, reported: str) -> None:
    """SystemExit unless the backend the engine reported is the backend the run asked for."""
    if reported == asked or (reported == _NO_REPORT and asked == _CPU):
        return
    if reported == _NO_REPORT:
        raise SystemExit(
            f"--backend {asked}: the engine lists no device in its reply, "
            f"so the run is not shown to use {asked}"
        )
    raise SystemExit(f"--backend {asked}: the engine reports {reported}")


def run_log(
    args: argparse.Namespace,
    results: dict[str, Outcome],
    devices: list[str],
    source: DeviceSource,
    evidence: DeviceEvidence,
) -> str:
    """The text saved beside a recording: engine, version, host, backends, devices, steps."""
    lines = [
        f"engine: {args.server}",
        f"version: {args.version}",
        f"host: {platform.platform()}",
        f"backend: {args.backend}",
        f"reported-backend: {reported_backend(devices)}",
        f"devices: {','.join(devices) or _NO_REPORT}",
        f"devices-from: {source}",
        f"device-use: {evidence.use}",
        f"device-evidence: {evidence.line or _NO_REPORT}",
        f"models: {args.models}",
    ]
    if args.server_flags:
        lines.append(f"server-flags: {args.server_flags}")
    if args.front:
        lines.append(f"front: {args.front}")
    lines += [f"STEP {args.server} {step} ok={o.ok} {o.detail}" for step, o in results.items()]
    return "\n".join(lines) + "\n"


def write_recording(out: Path, doc: dict[str, Any], log: str) -> str:
    """Write the recording and its log with each home directory and the hostname scrubbed."""
    hostname = socket.gethostname()
    out.parent.mkdir(parents=True, exist_ok=True)
    scrubbed = scrub_recording(doc, hostname)
    out.write_text(json.dumps(scrubbed, indent=1) + "\n", encoding="utf-8")
    log = scrub_recording(log, hostname)
    out.with_suffix(".log").write_text(log, encoding="utf-8")
    return log


def token_from(args: argparse.Namespace) -> str | None:
    """The bearer token held in the variable that --token-env names; SystemExit when it is empty."""
    if not args.token_env:
        return None
    token = os.environ.get(args.token_env, "")
    if not token:
        raise SystemExit(f"--token-env {args.token_env}: the variable is empty or not set")
    return token


def main() -> int:
    args = build_parser().parse_args()
    setup = setup_from(args)
    token = token_from(args)
    with (
        tempfile.TemporaryDirectory() as root,
        recording(
            args.url,
            token=token,
            embed_url=args.embed_url or None,
            vision_url=args.vision_url or None,
            rerank_url=args.rerank_url or None,
        ) as (
            proxy_url,
            tape,
        ),
        configured(proxy_url, setup, Path(root)),
    ):
        results = run_steps(setup)
    device_url = args.device_url or args.url
    device_token = token if device_url == args.url else None
    devices, source = device_evidence(device_url, device_token, args.engine_log)
    check_backend(args.backend, reported_backend(devices))
    evidence = run_evidence(device_url, device_token, args.engine_log)
    check_device_use(args.backend, evidence)
    doc = fixture_json(args.server, args.version, setup, results, tape)
    log = write_recording(args.out, doc, run_log(args, results, devices, source, evidence))
    print(log, end="")
    return 0 if all(o.ok for o in results.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
