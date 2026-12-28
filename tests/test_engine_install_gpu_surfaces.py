"""A fake Vulkan or ROCm host installs its llama.cpp pack through the CLI, REST and MCP."""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

import lilbee.mcp_server as mcp_server
from lilbee.app import engine_service
from lilbee.catalog import runnable
from lilbee.cli import app as cli_app
from lilbee.core.config import Config, cfg
from lilbee.core.config.enums import EngineSetting
from lilbee.providers.fleet import binary as binary_mod
from lilbee.providers.fleet import first_use
from lilbee.providers.fleet.engines.base import EngineName
from lilbee.providers.fleet.engines.llama import _PACK_VERSION
from lilbee.providers.fleet.host_caps import HostCaps, collect
from lilbee.server.routes import engines as routes
from tests._litestar_test_client import create_test_client
from tests._published import pack_row, publish_table
from tests.test_first_use_engine import make_pack

AMD = 0x1002
INTEL = 0x8086
NVIDIA = 0x10DE
ENGINE = EngineName.LLAMA.value
NUMA_WARNING = (
    "This computer has an AMD GPU that the llama.cpp ROCm build serves, but the NUMA library "
    "(libnuma) is missing. lilbee installs the CPU build. Install it with 'sudo apt install "
    "libnuma1' (or 'sudo dnf install numactl-libs'), then run lilbee engine install llama.cpp."
)
LOADER_ADVICE = "For the Vulkan build, install the Vulkan loader (libvulkan1 or vulkan-loader)."


def _linux(**facts: Any) -> HostCaps:
    return collect(system="Linux", machine="x86_64", cpu_info={"flags": ["avx2"]}, **facts)


ROCM_HOST = _linux(
    nvidia=None, display_vendors=(AMD,), amd_gfx=("gfx1100",), libnuma=True, vulkan_loader=True
)
VULKAN_HOST = _linux(nvidia=None, display_vendors=(INTEL,), vulkan_loader=True)
ROCM_HOST_NO_LIBRARIES = _linux(nvidia=None, display_vendors=(AMD,), amd_gfx=("gfx1100",))


@pytest.fixture(autouse=True)
def _isolated(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    snapshot = cfg.model_copy()
    monkeypatch.setenv("LILBEE_DATA", str(tmp_path))
    monkeypatch.setenv("LILBEE_MCP_ENGINES_ENABLED", "true")
    cfg.data_root = tmp_path
    cfg.models_dir = tmp_path / "models"
    cfg.llama_server_path = ""
    cfg.allow_http_engines = True
    cfg.mcp_engines_enabled = True
    cfg.preferred_engine = EngineSetting.AUTO
    cfg.engine_choices = None
    monkeypatch.setattr(binary_mod, "_bundled_tool", lambda _tool: None)
    monkeypatch.setattr(binary_mod.shutil, "which", lambda _name: None)
    yield
    mcp_server.set_http_mounted(False)
    for name in Config.model_fields:
        setattr(cfg, name, getattr(snapshot, name))


def _on_host(
    host: HostCaps, cell: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> list[str]:
    """Make *host* the computer, publish a pack for *cell*, and return the cells fetched."""
    wheel = tmp_path / "pack" / "llama.whl"
    wheel.parent.mkdir()
    sha = make_pack(wheel, cell)
    publish_table(monkeypatch, pack_row(EngineName.LLAMA, _PACK_VERSION, cell), sha)
    monkeypatch.setattr(runnable, "session_host", lambda: host)
    monkeypatch.setattr(engine_service, "refresh_session_host", lambda: host)
    fetched: list[str] = []

    def fake(_lock: Any, fetched_cell: str, *, dest: Path, **_signals: Any) -> Path:
        fetched.append(fetched_cell)
        dest.mkdir(parents=True, exist_ok=True)
        copy = dest / wheel.name
        copy.write_bytes(wheel.read_bytes())
        return copy

    monkeypatch.setattr(first_use, "fetch_frozen", fake)
    return fetched


def _cli() -> tuple[str, str]:
    result = CliRunner().invoke(cli_app, ["--json", "engine", "install", ENGINE])
    assert result.exit_code == 0, result.output
    reply = json.loads(result.stdout.strip().splitlines()[-1])
    return str(reply["installed"]).rsplit("(", 1)[1].rstrip(")"), str(reply["note"])


def _rest() -> tuple[str, str]:
    with create_test_client([routes.engine_install_route], debug=False) as client:
        res = client.post("/api/engines/install", json={"engine": ENGINE})
    assert res.status_code == 200, res.text
    return str(res.json()["backend"]), str(res.json()["note"])


def _mcp() -> tuple[str, str]:
    body = mcp_server.engine_install_tool(ENGINE)
    assert "error" not in body, body
    return str(body["backend"]), str(body["note"])


SURFACES = [
    pytest.param(_cli, id="cli"),
    pytest.param(_rest, id="rest"),
    pytest.param(_mcp, id="mcp"),
]


@pytest.mark.parametrize(
    ("host", "backend"),
    [
        pytest.param(ROCM_HOST, "rocm", id="rocm"),
        pytest.param(VULKAN_HOST, "vulkan", id="vulkan"),
    ],
)
@pytest.mark.parametrize("surface", SURFACES)
def test_a_gpu_host_installs_its_gpu_pack_on_every_surface(
    surface: Callable[[], tuple[str, str]],
    host: HostCaps,
    backend: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    fetched = _on_host(host, f"linux-x86_64-{backend}", tmp_path, monkeypatch)
    with caplog.at_level(logging.WARNING, logger=first_use.__name__):
        assert surface() == (backend, "")
    assert fetched == [f"linux-x86_64-{backend}"]
    assert caplog.records == []


@pytest.mark.parametrize("surface", SURFACES)
def test_a_rocm_card_without_the_libraries_installs_the_cpu_pack_and_the_warning_names_both(
    surface: Callable[[], tuple[str, str]],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    fetched = _on_host(ROCM_HOST_NO_LIBRARIES, "linux-x86_64-cpu", tmp_path, monkeypatch)
    with caplog.at_level(logging.WARNING, logger=first_use.__name__):
        assert surface() == ("cpu", f"{NUMA_WARNING} {LOADER_ADVICE}")
    assert fetched == ["linux-x86_64-cpu"]
    assert caplog.messages == [f"{NUMA_WARNING} {LOADER_ADVICE}"]


@pytest.mark.parametrize("surface", SURFACES)
def test_an_old_nvidia_driver_installs_the_cpu_pack_and_the_reply_says_why(
    surface: Callable[[], tuple[str, str]],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    card = {"name": "RTX 3090", "cc": [8, 6]}
    host = _linux(nvidia={"driver": "470.0", "cuda_driver": 11040, "gpus": [card]})
    _on_host(host, "linux-x86_64-cpu", tmp_path, monkeypatch)
    backend, note = surface()
    assert backend == "cpu"
    assert note.startswith("The NVIDIA driver for RTX 3090 offers CUDA 11.4")
    assert note.endswith("Update the driver. lilbee installs the CPU build.")


_CARD = "NVIDIA GeForce RTX 3090"
_UNREAD_CARDS = {"driver": "1", "cuda_driver": None, "gpus": None}
_UNREAD_DRIVER = {"driver": "1", "cuda_driver": None, "gpus": [{"name": _CARD, "cc": [8, 6]}]}


@pytest.mark.parametrize(
    ("host", "note"),
    [
        pytest.param(
            _linux(nvidia=_UNREAD_CARDS),
            "The NVIDIA driver answers could not be read, so lilbee installs the CPU build.",
            id="cards-unread",
        ),
        pytest.param(
            _linux(nvidia=_UNREAD_DRIVER),
            f"lilbee could not read the CUDA version of the NVIDIA driver for {_CARD}, and the "
            "llama.cpp CUDA build needs CUDA 12.4. Update the driver. "
            "lilbee installs the CPU build.",
            id="driver-unread",
        ),
        pytest.param(
            _linux(nvidia=None, display_vendors=(NVIDIA,)),
            "lilbee found no usable NVIDIA driver for the NVIDIA GPU of this computer, "
            "so lilbee installs the CPU build.",
            id="no-driver",
        ),
        pytest.param(
            _linux(
                nvidia={"driver": "1", "cuda_driver": 12040, "gpus": []},
                display_vendors=(NVIDIA,),
            ),
            "lilbee found no usable NVIDIA driver for the NVIDIA GPU of this computer, "
            "so lilbee installs the CPU build.",
            id="driver-lists-no-card",
        ),
    ],
)
@pytest.mark.parametrize("surface", SURFACES)
def test_a_cpu_pack_from_a_failed_nvidia_probe_says_why_on_every_surface(
    surface: Callable[[], tuple[str, str]],
    host: HostCaps,
    note: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _on_host(host, "linux-x86_64-cpu", tmp_path, monkeypatch)
    assert surface() == ("cpu", note)


@pytest.mark.parametrize(
    "controllers", [pytest.param((AMD,), id="display"), pytest.param((), id="compute")]
)
def test_a_missing_library_outranks_an_unread_nvidia_probe(
    controllers: tuple[int, ...], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    host = _linux(nvidia=_UNREAD_CARDS, display_vendors=controllers, amd_gfx=("gfx1100",))
    _on_host(host, "linux-x86_64-cpu", tmp_path, monkeypatch)
    assert _cli()[1].startswith("This computer has an AMD GPU that the llama.cpp ROCm build")


def test_an_intel_gpu_beside_a_driverless_nvidia_gpu_keeps_the_vulkan_advice(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    host = _linux(nvidia=None, display_vendors=(INTEL, NVIDIA))
    _on_host(host, "linux-x86_64-cpu", tmp_path, monkeypatch)
    assert _cli() == (
        "cpu",
        "lilbee found no usable NVIDIA driver for the NVIDIA GPU of this computer, "
        f"so lilbee installs the CPU build. {LOADER_ADVICE}",
    )


@pytest.mark.parametrize(
    ("vendor_id", "vendor"),
    [pytest.param(AMD, "AMD", id="amd"), pytest.param(INTEL, "Intel", id="intel")],
)
@pytest.mark.parametrize("surface", SURFACES)
def test_a_failed_nvidia_probe_beside_another_gpu_names_that_gpu_and_keeps_the_advice(
    surface: Callable[[], tuple[str, str]],
    vendor_id: int,
    vendor: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    host = _linux(nvidia=_UNREAD_CARDS, display_vendors=(vendor_id,))
    _on_host(host, "linux-x86_64-cpu", tmp_path, monkeypatch)
    assert surface() == (
        "cpu",
        f"This computer has an {vendor} GPU, and no llama.cpp pack can use it here. "
        f"lilbee installs the CPU build. {LOADER_ADVICE} To use your own build, set "
        "LILBEE_LLAMA_SERVER_PATH to your llama-server.",
    )


@pytest.mark.parametrize(
    ("facts", "vendor"),
    [
        pytest.param({"amd_gfx": ("gfx906",)}, "AMD", id="amd-compute-card"),
        pytest.param({"display_vendors": (NVIDIA,)}, "NVIDIA", id="nvidia-on-arm"),
        pytest.param(
            {
                "nvidia": {
                    "driver": "1",
                    "cuda_driver": 12040,
                    "gpus": [{"name": "card0", "cc": [8, 6]}],
                }
            },
            "NVIDIA",
            id="nvidia-card-without-a-controller",
        ),
    ],
)
def test_a_gpu_with_no_llama_pack_is_named(
    facts: dict[str, Any], vendor: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    facts = {"nvidia": None, **facts}
    host = collect(system="Linux", machine="aarch64", cpu_info={}, **facts)
    monkeypatch.setattr(runnable, "session_host", lambda: host)
    warning = first_use.unserved_gpu_warning()
    assert warning is not None
    assert warning.message == (
        f"This computer has an {vendor} GPU, and no llama.cpp pack can use it here. "
        "lilbee installs the CPU build."
    )
