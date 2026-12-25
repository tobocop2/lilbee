#!/usr/bin/env python3
"""Acceptance for #2459: a GPU engine that runs on the CPU must not pass as a GPU run.

Usage: accept.py --packs DIR [--e2e VENV_LILBEE_PYTHON --models DIR]

DIR holds one extracted engine wheel per folder: rocm-1.12032.1, rocm-1.13614.1, cpu-1.12032.1.
Each row prints: group, input, expected, observed, GREEN or RED. The expected column is written by
hand from the issue and from the engine's own log, never computed by the code under test. A row
that names a behaviour the base already has is a CONTROL and must be GREEN.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
FIXTURES = ROOT / "tests" / "conformance" / "fixtures" / "engines"
EMPTY_PROBE = "Available devices:\n  (none)\n"
AMD = 0x1002
INTEL = 0x8086

rows: list[tuple[str, str, str, str, bool]] = []


def row(group: str, name: str, expected: str, observed: str) -> None:
    rows.append((group, name, expected, observed, expected == observed))


class Records(logging.Handler):
    def __init__(self) -> None:
        super().__init__(logging.WARNING)
        self.lines: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.lines.append(record.getMessage())


def captured() -> Records:
    handler = Records()
    logger = logging.getLogger("lilbee")
    logger.handlers = [handler]
    logger.setLevel(logging.WARNING)
    return handler


def server_of(pack: Path) -> Path:
    return next(pack.rglob("llama-server"))


def reaction(binary: Path, *, discrete: bool) -> str:
    """What the base check does with an empty device list from *binary* on an AMD host."""
    from lilbee.providers.base import ProviderError
    from lilbee.providers.fleet import rocm_runtime

    rocm_runtime._amd_gpu_present = lambda: True
    rocm_runtime._amd_discrete_gpu_proven = lambda: discrete
    logs = captured()
    try:
        rocm_runtime.assert_rocm_devices_usable(binary, [], EMPTY_PROBE)
    except ProviderError:
        return "refuses"
    return "warns" if logs.lines else "silent"


def pack_rows(packs: Path) -> None:
    """Group A: does the #389 check reach each real pack?"""
    from lilbee.providers.fleet import rocm_runtime

    for name, is_hip in (("rocm-1.12032.1", True), ("rocm-1.13614.1", True), ("cpu-1.12032.1", False)):
        binary = server_of(packs / name)
        modules = sorted(p.name for p in binary.parent.glob("libggml-hip.so*"))
        row("A-oracle", f"{name}: the pack ships a HIP backend module", str(is_hip), str(bool(modules)))
        seen = rocm_runtime._links_hip_runtime(binary, dict(os.environ))
        row("A", f"{name}: the check knows it is a HIP build", str(is_hip), str(seen))
        row("A", f"{name}: no device, discrete AMD card", "refuses" if is_hip else "silent",
            reaction(binary, discrete=True))
        row("A", f"{name}: no device, discrete card not proven", "warns" if is_hip else "silent",
            reaction(binary, discrete=False))


def cuda_control() -> None:
    """The CUDA arm already reads the backend module beside the binary."""
    from lilbee.providers.fleet import cuda_runtime

    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        (folder / "llama-server").write_bytes(b"")
        (folder / "libggml-cuda.so").write_bytes(b"")
        row("A-control", "CUDA module beside the binary is a CUDA build", "True",
            str(cuda_runtime._is_cuda_build(folder / "llama-server", dict(os.environ))))


def presence_rows() -> None:
    """Group B: a compute-only card (PCI class 0x12) is a GPU."""
    from lilbee.providers.fleet import gpu_hardware

    saved = gpu_hardware._SYSFS_PCI_DEVICE_DIR
    for label, class_code, vendor, expected in (
        ("AMD display class 0x030000", "0x030000", AMD, True),
        ("AMD 3D class 0x030200", "0x030200", AMD, True),
        ("AMD processing accelerator class 0x120000", "0x120000", AMD, True),
        ("AMD network class 0x020000", "0x020000", AMD, False),
        ("Intel processing accelerator class 0x120000 (an NPU, not a GPU)", "0x120000", INTEL, False),
    ):
        with tempfile.TemporaryDirectory() as tmp:
            card = Path(tmp) / "0000:83:00.0"
            card.mkdir()
            (card / "class").write_text(class_code + "\n", encoding="utf-8")
            (card / "vendor").write_text(f"0x{vendor:04x}\n", encoding="utf-8")
            (card / "driver").mkdir()
            gpu_hardware._SYSFS_PCI_DEVICE_DIR = Path(tmp)
            row("B", label, str(expected), str(vendor in gpu_hardware.installed_gpu_vendor_ids()))
    gpu_hardware._SYSFS_PCI_DEVICE_DIR = saved


def expected_use(text: str) -> str:
    """The oracle: the engine's own lines, read by hand-written patterns."""
    layers = re.findall(r"offloaded (\d+)/(\d+) layers", text)
    if layers:
        done, total = (int(n) for n in layers[-1])
        return "cpu" if done == 0 else "gpu" if done == total else "partial"
    buffers = re.findall(r"load_tensors:\s+(\S+) model buffer size\s*=\s*([\d.]+)", text)
    if not buffers:
        return "unknown"
    gpu = any(not d.startswith("CPU") and not d.endswith("_Host") and float(v) > 0 for d, v in buffers)
    return "gpu" if gpu else "cpu"


def base_says(text: str) -> str:
    """What the base reports about the device from one engine log: cpu, gpu, or nothing."""
    from lilbee.providers.fleet import readback
    from lilbee.providers.roles import WorkerRole

    logs = captured()
    spills: list = []
    with tempfile.TemporaryDirectory() as tmp:
        readback.engine_log_path(Path(tmp), "m").write_text(text, encoding="utf-8")
        # est_host_bytes=0 is what a plan made with no device carries.
        readback.check_launch(Path(tmp), "m", WorkerRole.CHAT, "chat", 1 << 30, {}, 0, 0, spills)
    said = " ".join(logs.lines + [w.line for w in spills])
    return "cpu" if re.search(r"\bCPU\b|system memory", said) else "nothing"


def log_rows() -> None:
    """Group C: the verdict the product owes for each real engine log, against what it says."""
    cases = {
        "MI300X pinned pack (ran on CPU)": HERE / "logs" / "mi300x-pinned.log",
        "MI300X 1.13614.1 pack (ran on GPU)": HERE / "logs" / "mi300x-next.log",
        "Intel iGPU, OpenVINO, 29/29 layers": FIXTURES / "openvino-gpu.log",
    }
    for label, path in cases.items():
        text = path.read_text(encoding="utf-8", errors="replace")
        use = expected_use(text)
        # A CPU run must be named. A GPU run and a silent engine say nothing new at the base.
        row("C", f"{label}: the product names a CPU run (evidence={use})",
            "cpu" if use == "cpu" else "nothing", base_says(text))


def recorded_rows() -> None:
    """Group D: does each recorded GPU row of docs/engine-results.md prove GPU use?"""
    doc = (ROOT / "docs" / "engine-results.md").read_text(encoding="utf-8")
    table = [line.split("|")[1:-1] for line in doc.splitlines() if line.startswith("| ")]
    for cells in (c for c in table if len(c) == 6):
        name, roles, machine, fixture = (cells[i].strip() for i in (0, 1, 2, 5))
        fixture = fixture.strip("`")
        if name in ("Recording", "Role") or not fixture or "CPU host" in machine:
            continue
        if name.endswith("-cpu"):
            continue
        log = (FIXTURES / fixture).with_suffix(".log")
        text = log.read_text(encoding="utf-8", errors="replace")
        held = "the engine's line is saved" if PLACEMENT_LINE.search(text) else "no engine line saved"
        row("D", f"{name} ({machine}) [{held}]", "proven", evidence_of(text, roles))


PLACEMENT_LINE = re.compile(
    r"offload(ed \d+/\d+|ing \d+ repeating) layers|model on (Cuda|Metal)\(|Layers \d+-\d+: \w+\[\d"
)


def evidence_of(text: str, roles: str) -> str:
    """What the saved log of one recording holds about the GPU."""
    if roles == "none":
        return "not a run"
    if PLACEMENT_LINE.search(text):
        return "proven"
    source = re.search(r"^devices-from: (\S+)", text, re.M)
    devices = re.search(r"^devices: (\S+)", text, re.M)
    engine_places_the_model = re.search(r"^engine: (mistralrs|tei|mlx-metal)", text, re.M)
    if source and devices and devices[1] != "none":
        if engine_places_the_model:
            return "proven"
        if source[1] == "memory":
            return "device holds memory, weights not named"
        return "device opened, no layer placement saved"
    return "none"


E2E_ENTRY = """\
import sys
from lilbee.providers.fleet import gpu_hardware, rocm_runtime
mode = sys.argv.pop(1)
if mode.startswith("amd"):
    gpu_hardware.installed_gpu_vendor_ids = lambda: frozenset({0x1002})
    rocm_runtime._amd_gpu_present = lambda: True
    rocm_runtime._amd_discrete_gpu_proven = lambda: not mode.endswith("unproven")
if mode.startswith("amd-widened"):
    rocm_runtime._links_hip_runtime = lambda binary, env: True
from lilbee.cli import app
app()
"""


def e2e_rows(python: str, packs: Path, chat: Path, embed: Path) -> None:
    """Group E: the real CLI self-check against a real pack, on a host with no AMD GPU.

    The 1.12032.1 ROCm pack fails to load its HIP backend here as it does on the MI300X, so
    only the three sysfs facts that say "there is an AMD card" are patched in the entry script.
    """
    import subprocess

    cases = (
        ("ROCm 1.12032.1 pack, AMD card", "rocm-1.12032.1", "amd", {}, "fails"),
        ("ROCm 1.12032.1 pack, no GPU on the host", "rocm-1.12032.1", "none", {}, "passes, says CPU"),
        ("ROCm 1.12032.1 pack, AMD card, GPU layers 0", "rocm-1.12032.1", "amd",
         {"LILBEE_N_GPU_LAYERS": "0"}, "passes, says CPU"),
        ("CPU pack, AMD card", "cpu-1.12032.1", "amd", {}, "passes, says CPU"),
        ("#389 check widened only, card proven discrete", "rocm-1.12032.1", "amd-widened", {}, "fails"),
        ("#389 check widened only, discrete not proven", "rocm-1.12032.1",
         "amd-widened-unproven", {}, "fails"),
    )
    for label, pack, mode, extra, expected in cases:
        with tempfile.TemporaryDirectory() as tmp:
            entry = Path(tmp) / "entry.py"
            entry.write_text(E2E_ENTRY, encoding="utf-8")
            server = server_of(packs / pack)
            env = {**os.environ, **extra, "LILBEE_DATA": str(Path(tmp) / "data"),
                   "LILBEE_LLAMA_SERVER_PATH": str(server),
                   "PATH": f"{server.parent}{os.pathsep}{os.environ['PATH']}"}
            done = subprocess.run(
                [python, str(entry), mode, "self-check", "--chat-model-path", str(chat),
                 "--embed-model-path", str(embed)],
                env=env, capture_output=True, text=True, timeout=600, check=False,
            )
        out = done.stdout + done.stderr
        named = bool(re.search(r"on (the )?CPU|runs on CPU|fall(ing)? back to (the )?CPU", out))
        observed = "fails" if done.returncode else "passes, says CPU" if named else "passes, names no device"
        row("E", f"{label} (rc={done.returncode})", expected, observed)
        for line in out.splitlines():
            if re.search(r"SELF-CHECK|WARNING|ERROR|CPU|GPU", line):
                print(f"   E-output [{label}] {line[:240]}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--packs", type=Path, required=True)
    parser.add_argument("--e2e", help="Python of the venv that holds lilbee at the tree under test.")
    parser.add_argument("--chat", type=Path)
    parser.add_argument("--embed", type=Path)
    args = parser.parse_args()
    pack_rows(args.packs)
    cuda_control()
    presence_rows()
    log_rows()
    recorded_rows()
    if args.e2e:
        e2e_rows(args.e2e, args.packs, args.chat, args.embed)
    for group, name, expected, observed, green in rows:
        print(f"{'GREEN' if green else 'RED  '} {group:9} {name} | expected={expected} observed={observed}")
    red = sum(not r[4] for r in rows)
    print(json.dumps({"rows": len(rows), "red": red}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
