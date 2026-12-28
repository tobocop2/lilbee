"""An engine install that takes the CPU build on a computer with a card says why."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest

from lilbee.app import engine_service
from lilbee.catalog import runnable
from lilbee.core.config import cfg
from lilbee.providers.fleet.engine_manifest import cell_key
from lilbee.providers.fleet.engines.base import EngineName
from lilbee.providers.fleet.engines.host_gate import PASS, HostGate
from lilbee.providers.fleet.engines.ik_llama import IK_LLAMA
from lilbee.providers.fleet.engines.lemonade import LemonadeAdapter
from lilbee.providers.fleet.engines.llama import _PACK_VERSION
from lilbee.providers.fleet.engines.openvino import NO_INTEL_DEVICE_LISTED, OpenvinoAdapter
from lilbee.providers.fleet.engines.tei import TEI
from lilbee.providers.fleet.host_caps import HostCaps, collect
from lilbee.providers.fleet.openvino_listing import parse_devices
from lilbee.server.handlers import engines as handlers
from lilbee.server.handlers.sse import SseStream
from tests._archives import make_pack
from tests._published import pack_row, publish, publish_table, row_for

CARD = "NVIDIA GeForce RTX 3090"
_UNREAD_CARDS = "The NVIDIA driver answers could not be read, so lilbee installs the CPU build."


def _host(cuda: int | None = 12080, compute: tuple[int, int] = (8, 6)) -> HostCaps:
    nvidia = {
        "driver": "565.57.01",
        "cuda_driver": cuda,
        "gpus": [{"name": CARD, "cc": list(compute)}],
    }
    return _linux(nvidia)


def _linux(nvidia: dict[str, Any] | None) -> HostCaps:
    return collect(system="Linux", machine="x86_64", cpu_info={"flags": ["avx2"]}, nvidia=nvidia)


NO_CARD = _linux(None)
UNREAD_CARDS = _linux({"driver": "565.57.01", "cuda_driver": None, "gpus": None})


@pytest.fixture(autouse=True)
def _isolated(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cfg, "models_dir", tmp_path / "models")
    monkeypatch.setattr(cfg, "preferred_engine", "auto")
    monkeypatch.setattr(cfg, "engine_choices", None)


def _install(
    name: EngineName,
    tool: str,
    licence: str,
    host: HostCaps,
    tmp_path: Path,
    mp: pytest.MonkeyPatch,
) -> engine_service.InstalledBuild:
    mp.setattr(runnable, "session_host", lambda: host)
    mp.setattr(engine_service, "refresh_session_host", lambda: host)
    wheel = tmp_path / "pack.tar.gz"
    sha = make_pack(wheel, tool=tool, licence=licence, row=row_for(name))
    publish(mp, name, sha, licence=licence)
    return engine_service.install(name.value, wheel)


@pytest.mark.parametrize(
    ("host", "note"),
    [
        pytest.param(
            _host(cuda=12070),
            f"The NVIDIA driver for {CARD} offers CUDA 12.7, and the TEI CUDA build needs CUDA "
            "12.8. Update the driver. lilbee installs the CPU build.",
            id="old-driver",
        ),
        pytest.param(
            _host(compute=(6, 1)),
            f"The NVIDIA GPU {CARD} has compute capability 6.1, and the TEI CUDA build needs "
            "7.5 or newer. lilbee installs the CPU build.",
            id="old-card",
        ),
        pytest.param(
            _host(compute=(11, 0)),
            f"The NVIDIA GPU {CARD} has compute capability 11.0, and no TEI CUDA build covers "
            "it. lilbee installs the CPU build.",
            id="no-cell",
        ),
        pytest.param(UNREAD_CARDS, _UNREAD_CARDS, id="cards-unread"),
        pytest.param(NO_CARD, "", id="no-card"),
    ],
)
def test_a_tei_install_of_the_cpu_build_says_why_on_a_computer_with_a_card(
    host: HostCaps, note: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    built = _install(
        EngineName.TEI, "text-embeddings-router", "Apache-2.0", host, tmp_path, monkeypatch
    )
    assert (built.backend, built.note) == ("cpu", note)


@pytest.mark.parametrize(
    ("host", "note"),
    [
        pytest.param(
            _host(cuda=12030),
            f"The NVIDIA driver for {CARD} offers CUDA 12.3, and the ik_llama.cpp CUDA build "
            "needs CUDA 12.4. Update the driver. lilbee installs the CPU build.",
            id="old-driver",
        ),
        pytest.param(
            _host(cuda=None),
            f"lilbee could not read the CUDA version of the NVIDIA driver for {CARD}, and the "
            "ik_llama.cpp CUDA build needs CUDA 12.4. Update the driver. "
            "lilbee installs the CPU build.",
            id="driver-unread",
        ),
        pytest.param(UNREAD_CARDS, _UNREAD_CARDS, id="cards-unread"),
        pytest.param(NO_CARD, "", id="no-card"),
    ],
)
def test_an_ik_llama_install_of_the_cpu_build_says_why_on_a_computer_with_a_card(
    host: HostCaps, note: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    built = _install(EngineName.IK_LLAMA, "llama-server", "MIT", host, tmp_path, monkeypatch)
    assert (built.backend, built.note) == ("cpu", note)


@pytest.mark.parametrize("adapter", [TEI, IK_LLAMA], ids=["tei", "ik"])
def test_a_host_that_gets_the_cuda_build_has_no_reason(adapter: Any) -> None:
    assert adapter.host_gate(_host()) == PASS


@pytest.mark.parametrize("order", [1, -1], ids=["newest-last", "newest-first"])
def test_the_reason_names_the_newest_card_in_either_order(order: int) -> None:
    cards = [{"name": "GTX 750", "cc": [5, 0]}, {"name": "GTX 1060", "cc": [6, 1]}]
    host = _linux({"driver": "1", "cuda_driver": 12080, "gpus": cards[::order]})
    assert "GTX 1060 has compute capability 6.1" in TEI.host_gate(host).reason


def test_an_unreadable_cpu_and_an_old_driver_are_both_named() -> None:
    nvidia = {"driver": "1", "cuda_driver": 12030, "gpus": [{"name": CARD, "cc": [8, 6]}]}
    host = collect(system="Linux", machine="x86_64", cpu_info={}, nvidia=nvidia)
    gate = IK_LLAMA.host_gate(host)
    assert (gate.ok, gate.known) == (True, False)
    assert gate.reason == (
        f"{host.avx2.reason} The NVIDIA driver for {CARD} offers CUDA 12.3, and the "
        "ik_llama.cpp CUDA build needs CUDA 12.4. Update the driver. "
        "lilbee installs the CPU build."
    )


_NO_IK_BUILD = "No ik_llama.cpp CUDA build exists for this computer. lilbee installs the CPU build."
_CARDS = {"driver": "1", "cuda_driver": 12080, "gpus": [{"name": CARD, "cc": [8, 6]}]}
_PROBE_FAILED = {"driver": "1", "cuda_driver": None, "gpus": None}


@pytest.mark.parametrize(
    ("system", "machine"), [("Windows", "AMD64"), ("Linux", "aarch64")], ids=["windows", "arm"]
)
@pytest.mark.parametrize(
    ("nvidia", "reason"),
    [(_PROBE_FAILED, _NO_IK_BUILD), (_CARDS, _NO_IK_BUILD), (None, "")],
    ids=["probe-failed", "card", "no-card"],
)
def test_ik_llama_with_no_cuda_build_for_the_computer_says_so(
    system: str, machine: str, nvidia: dict[str, Any] | None, reason: str
) -> None:
    cpu = {"flags": ["avx2", "asimd"]}
    host = collect(system=system, machine=machine, cpu_info=cpu, nvidia=nvidia)
    assert IK_LLAMA.host_gate(host).reason == reason


async def test_a_cancel_during_the_tools_keeps_the_reason_in_the_note(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    built = engine_service.InstalledBuild("tei", "1", "cpu", "Update the driver.")

    def cancelled(name: str, **_signals: Any) -> engine_service.InstalledBuild:
        raise engine_service.ToolCancelledError(built)

    monkeypatch.setattr(engine_service, "install", cancelled)
    sse = SseStream()
    sse.stop_by_user()
    await asyncio.to_thread(handlers._install_blocking, "tei", sse)
    frames = []
    while (frame := await sse.queue.get()) is not None:
        frames.append(frame)
    body = json.loads(frames[-1].split("data: ", 1)[1])
    assert body["note"] == (
        "Update the driver. The engine is installed. A tool that it needs is not. Install again."
    )


_AMD = 0x1002
_INTEL = 0x8086
_NVIDIA = 0x10DE
_NO_DRIVER = (
    "lilbee found no usable NVIDIA driver for the NVIDIA GPU of this computer, "
    "so lilbee installs the CPU build."
)


def _no_build(engine: str, vendor: str) -> str:
    return (
        f"{engine} has no build for the {vendor} GPU of this computer, "
        "so lilbee installs the CPU build."
    )


def _gpus_only(*vendors: int, amd_gfx: tuple[str, ...] = (), system: str = "Linux") -> HostCaps:
    return collect(
        system=system,
        machine="x86_64",
        cpu_info={"flags": ["avx2"]},
        nvidia=None,
        display_vendors=vendors,
        amd_gfx=amd_gfx,
    )


@pytest.mark.parametrize(
    ("name", "tool", "licence", "label"),
    [
        pytest.param(EngineName.TEI, "text-embeddings-router", "Apache-2.0", "TEI", id="tei"),
        pytest.param(EngineName.IK_LLAMA, "llama-server", "MIT", "ik_llama.cpp", id="ik"),
    ],
)
@pytest.mark.parametrize(
    ("host", "vendor"),
    [
        pytest.param(_gpus_only(_AMD), "AMD", id="amd"),
        pytest.param(_gpus_only(_INTEL), "Intel", id="intel"),
        pytest.param(_gpus_only(_INTEL, _AMD), "AMD", id="both"),
        pytest.param(_gpus_only(amd_gfx=("gfx942",)), "AMD", id="amd-compute-card"),
    ],
)
def test_a_cpu_build_on_an_amd_or_intel_gpu_names_the_engine_and_the_gpu(
    name: EngineName,
    tool: str,
    licence: str,
    label: str,
    host: HostCaps,
    vendor: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    built = _install(name, tool, licence, host, tmp_path, monkeypatch)
    assert (built.backend, built.note) == ("cpu", _no_build(label, vendor))


@pytest.mark.parametrize(
    ("adapter", "label"),
    [pytest.param(TEI, "TEI", id="tei"), pytest.param(IK_LLAMA, "ik_llama.cpp", id="ik")],
)
@pytest.mark.parametrize(
    ("vendor_id", "vendor"),
    [pytest.param(_AMD, "AMD", id="amd"), pytest.param(_INTEL, "Intel", id="intel")],
)
def test_a_failed_nvidia_probe_beside_another_gpu_names_that_gpu(
    adapter: Any, label: str, vendor_id: int, vendor: str
) -> None:
    host = collect(
        system="Linux",
        machine="x86_64",
        cpu_info={"flags": ["avx2"]},
        nvidia={"driver": "1", "cuda_driver": None, "gpus": None},
        display_vendors=(vendor_id,),
    )
    assert adapter.host_gate(host).reason == _no_build(label, vendor)


@pytest.mark.parametrize("adapter", [TEI, IK_LLAMA], ids=["tei", "ik"])
def test_an_nvidia_gpu_with_no_driver_is_named(adapter: Any) -> None:
    assert adapter.host_gate(_gpus_only(_NVIDIA)).reason == _NO_DRIVER


def test_ik_llama_with_no_cuda_build_names_the_nvidia_gpu_it_cannot_use() -> None:
    gate = IK_LLAMA.host_gate(_gpus_only(_NVIDIA, system="Windows"))
    assert gate.reason == _no_build("ik_llama.cpp", "NVIDIA")


def test_a_second_openvino_install_succeeds_and_says_what_openvino_lists(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(OpenvinoAdapter, "_listed", staticmethod(lambda _b: parse_devices("")))
    host = _gpus_only(_INTEL)
    monkeypatch.setattr(runnable, "session_host", lambda: host)
    monkeypatch.setattr(engine_service, "refresh_session_host", lambda: host)
    # The OpenVINO build ships in a llama.cpp pack.
    row = pack_row(EngineName.LLAMA, _PACK_VERSION, cell_key(host, "openvino"))
    wheel = tmp_path / "pack.tar.gz"
    publish_table(monkeypatch, row, make_pack(wheel, tool="llama-server", row=row))
    first = engine_service.install(EngineName.OPENVINO.value, wheel)
    again = engine_service.install(EngineName.OPENVINO.value, wheel)
    assert (again.backend, again.note) == (first.backend, NO_INTEL_DEVICE_LISTED)


def test_a_user_binary_does_not_lift_the_refusal_of_the_host(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(LemonadeAdapter, "host_gate", lambda _s, _h: HostGate(False, "No NPU."))
    monkeypatch.setattr(LemonadeAdapter, "user_binary", lambda _s: Path("own"))
    with pytest.raises(engine_service.EngineRefusedError, match="No NPU"):
        engine_service.install(EngineName.LEMONADE.value)
