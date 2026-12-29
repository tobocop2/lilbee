"""The launch argv of every shipped adapter for one fixed request, as a JSON-ready mapping."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path, PurePosixPath

import pytest

from lilbee.catalog import runnable, xdna
from lilbee.catalog.types import ModelTask
from lilbee.core.config import cfg
from lilbee.providers.fleet import adapters
from lilbee.providers.fleet.engines import choice, mlx, openvino
from lilbee.providers.fleet.engines.base import EngineName, LaunchRequest
from lilbee.providers.fleet.host_caps import collect
from lilbee.providers.fleet.openvino_listing import ListedDevice

BINARY = PurePosixPath("/engines/bin/server")
MODEL = PurePosixPath("/models/model.gguf")
THREADS = 8
HELP = "  --device <dev>  devices\n  -ts, --tensor-split N0,N1  split\n  --pooling TYPE  pooling\n"


def list_intel_graphics(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make the OpenVINO runtime list the CPU and an Intel GPU, so a launch is offered."""
    both = staticmethod(
        lambda _binary: (
            ListedDevice("CPU", "cpu"),
            ListedDevice("GPU", "Intel UHD (iGPU)"),
        )
    )
    monkeypatch.setattr(openvino.OpenvinoAdapter, "_listed", both)


def launch_argvs(
    monkeypatch: pytest.MonkeyPatch, models_dir: Path
) -> dict[str, dict[str, list[str]]]:
    """Engine name -> role value -> argv, with the host inputs of the argv pinned."""
    monkeypatch.setattr(adapters, "engine_thread_count", lambda: THREADS)
    monkeypatch.setattr(adapters, "engine_help", lambda _binary: HELP)
    list_intel_graphics(monkeypatch)
    monkeypatch.setattr(mlx, "_GUARD", Path("/lilbee/mlx_guard.py"))
    monkeypatch.setattr(cfg, "models_dir", models_dir)
    monkeypatch.setattr(
        runnable,
        "session_host",
        lambda: collect(system="Darwin", machine="arm64", cpu_info={}, nvidia=None),
    )
    ticket = xdna.write_ticket(models_dir, "qwen3:0.6b", ModelTask.CHAT)
    request = LaunchRequest(
        binary=Path(BINARY),
        model_path=Path(MODEL),
        devices=(0, 1),
        n_gpu_layers=99,
        slots=2,
        ctx_per_slot=4096,
        device_names=("CUDA0", "CUDA1"),
        tensor_split=(1, 1),
    )
    # The host is Metal, where mistral.rs refuses a split, so it gets one card.
    one_card = replace(request, devices=(0,), device_names=("CUDA0",), tensor_split=())
    per_engine = {
        EngineName.LEMONADE: replace(request, model_path=ticket),
        EngineName.MISTRAL: one_card,
    }
    found: dict[str, dict[str, list[str]]] = {}
    for name, adapter in choice.ADAPTERS.items():
        roles = sorted(adapter.served_roles, key=lambda role: role.value)
        found[name.value] = {
            role.value: adapter.launch_argv(
                adapter.role_spec(role, None, None), per_engine.get(name, request)
            )
            for role in roles
        }
    return found
