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
from lilbee.providers.fleet.engines.base import EngineName
from lilbee.providers.fleet.engines.host_gate import PASS
from lilbee.providers.fleet.engines.ik_llama import IK_LLAMA
from lilbee.providers.fleet.engines.tei import TEI
from lilbee.providers.fleet.host_caps import HostCaps, collect
from lilbee.server.handlers import engines as handlers
from lilbee.server.handlers.sse import SseStream
from tests._archives import make_pack
from tests._published import publish, row_for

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
