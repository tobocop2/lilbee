"""The OpenVINO adapter: gate, per-process device, missing graphics runtime, proof rows."""

from __future__ import annotations

import json
import os
import subprocess
import time
from dataclasses import replace
from pathlib import Path

import pytest

from lilbee.catalog import runnable
from lilbee.providers.base import ProviderError, ProviderErrorKind
from lilbee.providers.fleet import engine_manifest, engine_store, host_caps
from lilbee.providers.fleet.engines import choice, openvino, proof
from lilbee.providers.fleet.engines.base import EngineName, LaunchRequest
from lilbee.providers.fleet.engines.llama import _PACK_VERSION
from lilbee.providers.fleet.engines.openvino import (
    GPU_MISSING,
    NO_INTEL_DEVICE_LISTED,
    NPU_MISSING,
    OPENVINO,
    OpenvinoAdapter,
    Presence,
)
from lilbee.providers.fleet.host_caps import HostCaps
from lilbee.providers.fleet.openvino_listing import ListedDevice, parse_devices
from lilbee.providers.roles import RoleTarget, WorkerRole
from tests._published import pack_row, render_table

FIXTURES = Path(__file__).parent / "fixtures" / "host_caps"
BINARY = Path("/engines/bin/llama-server")
TWO_GPU_LIST = (
    Path(__file__).parent
    / "conformance"
    / "fixtures"
    / "engines"
    / "openvino-two-gpu.list-devices.log"
).read_text(encoding="utf-8")
ONE_GPU_LIST = (
    "Available devices:\n"
    "  OPENVINO0: GGML_OPENVINO_DEVICE=CPU - cpu (1 MiB, 1 MiB free)\n"
    "  OPENVINO1: GGML_OPENVINO_DEVICE=GPU (selected) - Intel UHD (iGPU) (1 MiB, 1 MiB free)\n"
)
INTEL_AND_NVIDIA_LIST = (
    "Available devices:\n"
    "  OPENVINO0: GGML_OPENVINO_DEVICE=CPU - cpu (1 MiB, 1 MiB free)\n"
    "  OPENVINO1: GGML_OPENVINO_DEVICE=GPU.0 - NVIDIA GeForce RTX 4050 (dGPU) (1 MiB, 1 MiB free)\n"
    "  OPENVINO2: GGML_OPENVINO_DEVICE=GPU.1 - Intel(R) Arc(TM) A380 (dGPU) (1 MiB, 1 MiB free)\n"
)
MANY_INTEL_LIST = (
    "Available devices:\n"
    "  OPENVINO0: GGML_OPENVINO_DEVICE=GPU.10 - Intel(R) Arc(TM) A (dGPU) (1 MiB, 1 MiB free)\n"
    "  OPENVINO1: GGML_OPENVINO_DEVICE=GPU.2 - Intel(R) Arc(TM) B (dGPU) (1 MiB, 1 MiB free)\n"
)
LOOKALIKE_LIST = (
    "Available devices:\n"
    "  OPENVINO0: GGML_OPENVINO_DEVICE=CPU - cpu (1 MiB, 1 MiB free)\n"
    "  OPENVINO1: GGML_OPENVINO_DEVICE=GPUX - Intel(R) thing (1 MiB, 1 MiB free)\n"
)


def _host(name: str) -> HostCaps:
    data = json.loads((FIXTURES / f"{name}.accel.json").read_text(encoding="utf-8"))
    accel = data["accel"]
    return host_caps.collect(
        system=data["system"],
        machine=data["machine"],
        cpu_info={},
        nvidia=None,
        accel_devices=None if accel is None else [tuple(pair) for pair in accel],
    )


def _request(target: RoleTarget) -> LaunchRequest:
    return LaunchRequest(
        binary=BINARY,
        model_path=Path("/models/m.gguf"),
        devices=(),
        n_gpu_layers=99,
        slots=1,
        ctx_per_slot=2048,
        target=target,
    )


def _argv(target: RoleTarget) -> list[str]:
    return OPENVINO.launch_argv(OPENVINO.role_spec(WorkerRole.CHAT, None, None), _request(target))


@pytest.fixture
def both_devices(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        OpenvinoAdapter, "_listed", staticmethod(lambda _b: parse_devices(ONE_GPU_LIST))
    )


@pytest.fixture
def cpu_only(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(OpenvinoAdapter, "_listed", staticmethod(lambda _b: parse_devices("")))


def test_a1_a_cpu_target_sets_the_cpu_device_for_that_process(both_devices: None) -> None:
    argv = _argv(RoleTarget.CPU)
    assert argv[:3] == ["/usr/bin/env", "GGML_OPENVINO_DEVICE=CPU", str(BINARY)]
    assert argv[argv.index("--n-gpu-layers") + 1] == "0"


def test_a1_a_gpu_target_sets_the_gpu_device_and_keeps_the_llama_form(both_devices: None) -> None:
    argv = _argv(RoleTarget.GPU)
    assert argv[:3] == ["/usr/bin/env", "GGML_OPENVINO_DEVICE=GPU", str(BINARY)]
    assert argv[argv.index("--model") + 1] == str(Path("/models/m.gguf"))


def test_a1_the_device_is_not_in_the_shared_environment() -> None:
    assert OPENVINO.runtime_env(Path("/b/server")) == {}


INTEL = 0x8086
NVIDIA = 0x10DE


def _linux(display: tuple[int, ...] = (), accel: list[tuple[str, str]] | None = None) -> HostCaps:
    return host_caps.collect(
        system="Linux",
        machine="x86_64",
        cpu_info={},
        nvidia=None,
        accel_devices=accel,
        display_vendors=display,
    )


def test_gate_an_intel_npu_host_is_offered() -> None:
    gate = OPENVINO.host_gate(_host("intel-core-ultra-linux"))
    assert (gate.ok, gate.known, gate.reason) == (True, True, "")


def test_gate_an_intel_gpu_host_is_offered() -> None:
    gate = OPENVINO.host_gate(_linux(display=(INTEL,), accel=[]))
    assert (gate.ok, gate.known, gate.reason) == (True, True, "")


def test_gate_a_host_with_only_another_vendor_gpu_is_refused() -> None:
    gate = OPENVINO.host_gate(_linux(display=(NVIDIA,), accel=[]))
    assert not gate.ok
    assert gate.reason == (
        "OpenVINO is offered on computers with an Intel GPU or an Intel NPU, "
        "and this computer has neither."
    )


def test_gate_a_host_that_lists_no_graphics_card_is_unknown_not_refused() -> None:
    gate = OPENVINO.host_gate(_host("no-accel-linux"))
    assert (gate.ok, gate.known) == (True, False)
    assert "could not be read" in gate.reason


def test_gate_an_unread_npu_list_beside_another_vendor_gpu_is_unknown() -> None:
    gate = OPENVINO.host_gate(_linux(display=(NVIDIA,), accel=None))
    assert (gate.ok, gate.known) == (True, False)


def test_gate_an_amd_npu_host_is_refused_when_it_has_no_intel_graphics() -> None:
    gate = OPENVINO.host_gate(_linux(display=(0x1002,), accel=[("0x1022", "0x17f0")]))
    assert not gate.ok


def test_s12_a_wrong_platform_is_refused_before_any_stage() -> None:
    for name in ("mac-arm64", "windows-amd64"):
        gate = OPENVINO.host_gate(_host(name))
        assert not gate.ok
        assert "not offered" in gate.reason


def test_s12_an_unread_platform_is_unknown() -> None:
    gate = OPENVINO.host_gate(
        host_caps.collect(system="Plan9", machine="mips", cpu_info={}, nvidia=None)
    )
    assert gate.known is False


NPU_ONLY_LIST = (
    "Available devices:\n"
    "  OPENVINO0: GGML_OPENVINO_DEVICE=CPU - cpu (1 MiB, 1 MiB free)\n"
    "  OPENVINO1: GGML_OPENVINO_DEVICE=NPU - Intel(R) AI Boost (1 MiB, 1 MiB free)\n"
)
_CPU_ADVICE = "place this role on the CPU"


def test_s4_a_gpu_target_without_intel_graphics_refuses_in_user_words(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _with_list(monkeypatch, NPU_ONLY_LIST)
    with pytest.raises(ProviderError) as raised:
        _argv(RoleTarget.GPU)
    assert str(raised.value) == GPU_MISSING
    assert "Intel graphics only" in GPU_MISSING
    assert "Intel compute runtime" in GPU_MISSING
    assert "does not switch to the CPU" in GPU_MISSING


def test_s4_the_refusal_texts_never_advise_the_cpu() -> None:
    assert _CPU_ADVICE not in GPU_MISSING
    assert _CPU_ADVICE not in NPU_MISSING
    assert _CPU_ADVICE not in NO_INTEL_DEVICE_LISTED


@pytest.mark.parametrize("target", [RoleTarget.CPU, RoleTarget.GPU, RoleTarget.NPU])
def test_s4_a_list_with_no_intel_device_refuses_every_target(
    cpu_only: None, target: RoleTarget
) -> None:
    with pytest.raises(ProviderError) as raised:
        _argv(target)
    assert str(raised.value) == NO_INTEL_DEVICE_LISTED
    assert "Intel GPU" in NO_INTEL_DEVICE_LISTED
    assert "Intel NPU" in NO_INTEL_DEVICE_LISTED
    assert "compute runtime" in NO_INTEL_DEVICE_LISTED


def test_s4_a_cpu_target_launches_beside_a_listed_intel_device(both_devices: None) -> None:
    assert _argv(RoleTarget.CPU)[1] == "GGML_OPENVINO_DEVICE=CPU"


def test_s4_the_targets_follow_the_device_list(cpu_only: None) -> None:
    assert OPENVINO.device_targets(BINARY) == frozenset()


def test_s4_both_devices_give_both_targets(both_devices: None) -> None:
    assert OPENVINO.device_targets(BINARY) == {RoleTarget.CPU, RoleTarget.GPU}


# Written from the line format of the recorded lists, not recorded on a Core Ultra machine.
# The live proof is owed on a Core Ultra host.
NPU_LIST = ONE_GPU_LIST + (
    "  OPENVINO2: GGML_OPENVINO_DEVICE=NPU - Intel(R) AI Boost (1 MiB, 1 MiB free)\n"
)


def test_npu_a_listed_npu_gives_the_npu_target(monkeypatch: pytest.MonkeyPatch) -> None:
    _with_list(monkeypatch, NPU_LIST)
    assert OPENVINO.device_targets(BINARY) == {
        RoleTarget.CPU,
        RoleTarget.GPU,
        RoleTarget.NPU,
    }


def test_npu_a_list_without_an_npu_gives_no_npu_target(both_devices: None) -> None:
    assert RoleTarget.NPU not in OPENVINO.device_targets(BINARY)


def test_npu_an_npu_target_sets_the_npu_device_and_one_slot(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _with_list(monkeypatch, NPU_LIST)
    request = replace(_request(RoleTarget.NPU), slots=4, ctx_per_slot=512)
    argv = OPENVINO.launch_argv(OPENVINO.role_spec(WorkerRole.CHAT, None, None), request)
    assert argv[:3] == ["/usr/bin/env", "GGML_OPENVINO_DEVICE=NPU", str(BINARY)]
    assert argv[argv.index("--parallel") + 1] == "1"
    assert argv[argv.index("--ctx-size") + 1] == "512"


def test_npu_the_engine_cap_is_the_npu_context_and_no_other_target_has_one() -> None:
    caps = {target: OPENVINO.ctx_cap(target) for target in RoleTarget}
    assert caps[RoleTarget.NPU] == 512
    assert [target for target, cap in caps.items() if cap is not None] == [RoleTarget.NPU]


def test_npu_the_argv_carries_the_context_the_plan_chose(monkeypatch: pytest.MonkeyPatch) -> None:
    _with_list(monkeypatch, NPU_LIST)
    request = replace(_request(RoleTarget.NPU), ctx_per_slot=256)
    argv = OPENVINO.launch_argv(OPENVINO.role_spec(WorkerRole.CHAT, None, None), request)
    assert argv[argv.index("--ctx-size") + 1] == "256"


def test_npu_a_target_without_an_npu_refuses_in_user_words(both_devices: None) -> None:
    with pytest.raises(ProviderError) as raised:
        _argv(RoleTarget.NPU)
    assert str(raised.value) == NPU_MISSING


def test_s4_the_listing_runs_the_binary_with_list_devices(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[list[str]] = []

    def fake(argv: list[str], **_kw: object) -> tuple[str, int]:
        seen.append(argv)
        return "Available devices:\n  OPENVINO0: GGML_OPENVINO_DEVICE=CPU (selected) - x\n", 0

    monkeypatch.setattr("lilbee.providers.fleet.engines.openvino.run_bounded", fake)
    assert OPENVINO.device_targets(BINARY) == frozenset()
    assert seen == [[str(BINARY), "--list-devices"]]


def test_s9_openvino_serves_chat_and_leaves_embed_and_rerank_to_the_canary() -> None:
    assert OPENVINO.served_roles == {WorkerRole.CHAT}
    with pytest.raises(ProviderError):
        OPENVINO.role_spec(WorkerRole.VISION, None, None)


def test_proof_the_npu_and_arc_are_not_run_so_auto_never_picks_openvino() -> None:
    assert proof.experimental_devices("openvino") == ("Intel Arc graphics", "Intel NPU")
    assert not proof.is_proven("openvino")


_OPENVINO_CELL = "linux-x86_64-openvino"
PUBLISHED_DIGEST = "cf0d45d0391653f910d2f6ab94a5282d5202d90b548f78ef20e706a419795a91"


@pytest.mark.parametrize(
    ("host_name", "cells"),
    [
        ("intel-core-ultra-linux", [_OPENVINO_CELL]),
        ("no-accel-linux", [_OPENVINO_CELL]),
        ("mac-arm64", []),
        ("windows-amd64", []),
    ],
)
def test_s12_the_shipped_record_names_the_openvino_pack_for_a_linux_x86_64_host_only(
    monkeypatch: pytest.MonkeyPatch, host_name: str, cells: list[str]
) -> None:
    """The record picks the pack by platform; the Intel check is the host gate, not the record."""
    monkeypatch.setattr(runnable, "session_host", lambda: _host(host_name))
    pin = OPENVINO.pin_record()
    assert list(pin["platforms"]) == cells
    assert pin["sha256"] == (PUBLISHED_DIGEST if cells else None)


# The Intel term of the RHEL 8 archive. The PyPI wheel the pack ships is Apache-2.0.
_INTEL_RUNTIME_TERM = "LicenseRef-Intel-OpenVINO-Distribution-License"
# The terms of the files the pack ships: llama.cpp and its vendored files (MIT, ISC, MIT-0,
# Unlicense, BSD-3-Clause, BSD-2-Clause), OpenVINO, oneTBB and oneDNN (Apache-2.0), hwloc
# (BSD-3-Clause) and the OpenCL loader (BSD-2-Clause).
_PACK_EXPRESSION = "MIT AND Apache-2.0 AND BSD-2-Clause AND MIT-0 AND Unlicense"


def _publish_llama_cells(monkeypatch: pytest.MonkeyPatch, cells: dict[str, str]) -> None:
    """Publish a llama.cpp wheel per cell at the version of the llama.cpp packs, on Linux x86_64."""
    rows = [
        (pack_row(EngineName.LLAMA, _PACK_VERSION, key, "2.34"), sha, 1)
        for key, sha in cells.items()
    ]
    monkeypatch.setattr(engine_manifest, "MANIFESTS", render_table(rows))
    monkeypatch.setattr(runnable, "session_host", lambda: _host("intel-core-ultra-linux"))


def test_pack_the_openvino_cell_of_the_llama_cpp_pack_is_the_engine_pack(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _publish_llama_cells(monkeypatch, {_OPENVINO_CELL: "a" * 64})
    pin = OPENVINO.pin_record()
    assert list(pin["platforms"]) == [_OPENVINO_CELL]
    assert pin["sha256"] == "a" * 64
    assert pin["platforms"][_OPENVINO_CELL]["min_os"] == "2.34"


def test_pack_the_version_is_the_version_of_the_llama_cpp_packs() -> None:
    assert OPENVINO.pin_record()["version"] == _PACK_VERSION


def test_pack_a_vulkan_or_cpu_llama_cpp_pack_is_not_the_openvino_pack(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _publish_llama_cells(
        monkeypatch, {"linux-x86_64-vulkan": "b" * 64, "linux-x86_64-cpu": "c" * 64}
    )
    pin = OPENVINO.pin_record()
    assert (pin["platforms"], pin["sha256"]) == ({}, None)


def test_licence_the_pack_declares_the_terms_of_the_files_it_ships() -> None:
    (expression,) = OPENVINO.pin_record()["licenses"]
    assert expression == _PACK_EXPRESSION
    assert _INTEL_RUNTIME_TERM not in expression


def test_licence_a_published_pack_passes_the_licence_check(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _publish_llama_cells(monkeypatch, {_OPENVINO_CELL: "a" * 64})
    lock = choice.pin_lock(OPENVINO.pin_record())
    engine_store._check_licences(lock)
    assert engine_store.licence_permitted(_PACK_EXPRESSION) is True


def test_the_adapter_ships_in_the_choice_table() -> None:
    assert choice.ADAPTERS[EngineName.OPENVINO] is OPENVINO


def _with_list(monkeypatch: pytest.MonkeyPatch, output: str) -> None:
    monkeypatch.setattr(OpenvinoAdapter, "_listed", staticmethod(lambda _b: parse_devices(output)))


def test_the_two_gpu_list_keeps_both_full_names() -> None:
    assert [d.name for d in parse_devices(TWO_GPU_LIST)] == ["CPU", "GPU.0", "GPU.1"]


def test_a_host_with_no_intel_gpu_reports_the_gpu_as_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _with_list(monkeypatch, TWO_GPU_LIST)
    assert OPENVINO.device_targets(BINARY) == frozenset()
    with pytest.raises(ProviderError) as raised:
        _argv(RoleTarget.GPU)
    assert str(raised.value) == NO_INTEL_DEVICE_LISTED


def test_an_intel_gpu_next_to_an_nvidia_card_is_the_one_launched(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _with_list(monkeypatch, INTEL_AND_NVIDIA_LIST)
    assert OPENVINO.device_targets(BINARY) == {RoleTarget.CPU, RoleTarget.GPU}
    assert _argv(RoleTarget.GPU)[1] == "GGML_OPENVINO_DEVICE=GPU.1"


@pytest.mark.parametrize(
    "description",
    [
        "Intel(R) UHD Graphics 630 (iGPU)",
        "Intel(R) Arc(TM) A770 Graphics (dGPU)",
        "Intel(R) Iris(R) Xe Graphics (iGPU)",
    ],
)
def test_real_intel_descriptions_are_offered(
    monkeypatch: pytest.MonkeyPatch, description: str
) -> None:
    _with_list(
        monkeypatch,
        f"  OPENVINO0: GGML_OPENVINO_DEVICE=GPU.0 - {description} (1 MiB, 1 MiB free)\n",
    )
    assert _argv(RoleTarget.GPU)[1] == "GGML_OPENVINO_DEVICE=GPU.0"


def test_a_card_that_only_mentions_intel_is_not_an_intel_gpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _with_list(
        monkeypatch,
        "  OPENVINO0: GGML_OPENVINO_DEVICE=GPU.0 - Foo (Intel-compatible) (1 MiB, 1 MiB free)\n",
    )
    assert OPENVINO.device_targets(BINARY) == frozenset()


def test_the_lowest_numbered_intel_gpu_wins_and_ten_follows_two(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _with_list(monkeypatch, MANY_INTEL_LIST)
    assert _argv(RoleTarget.GPU)[1] == "GGML_OPENVINO_DEVICE=GPU.2"


def test_a_name_that_only_starts_with_gpu_is_not_a_gpu(monkeypatch: pytest.MonkeyPatch) -> None:
    _with_list(monkeypatch, LOOKALIKE_LIST)
    assert OPENVINO.device_targets(BINARY) == frozenset()


def test_one_plain_gpu_still_launches_as_gpu(monkeypatch: pytest.MonkeyPatch) -> None:
    _with_list(monkeypatch, ONE_GPU_LIST)
    assert _argv(RoleTarget.GPU)[1] == "GGML_OPENVINO_DEVICE=GPU"
    assert OPENVINO.device_targets(BINARY) == {RoleTarget.CPU, RoleTarget.GPU}


_PARTIAL_LIST = "Available devices:\n  OPENVINO0: GGML_OPENVINO_DEVICE=CPU (selected) - x\n"


def _probe_exits(
    monkeypatch: pytest.MonkeyPatch, output: str, code: int
) -> list[dict[str, object]]:
    """Fake the probe run; the returned list collects the keyword arguments of each run."""
    seen: list[dict[str, object]] = []

    def fake(_argv: list[str], **kw: object) -> tuple[str, int]:
        seen.append(kw)
        return output, code

    monkeypatch.setattr("lilbee.providers.fleet.engines.openvino.run_bounded", fake)
    return seen


def _expected(how: str) -> str:
    return (
        f"The device probe ({BINARY.name} --list-devices) {how}, so its device list "
        "may be incomplete and the engine cannot be planned from it. A GPU driver fault, "
        "the out-of-memory killer or a service manager can end the probe.\n"
        f"The probe reported: {_PARTIAL_LIST.strip()}"
    )


def test_a_listing_that_exits_non_zero_raises_with_the_exit_status(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _probe_exits(monkeypatch, _PARTIAL_LIST, 3)
    with pytest.raises(ProviderError) as raised:
        OPENVINO.device_targets(BINARY)
    assert str(raised.value) == _expected("exited with status 3")
    assert raised.value.kind is ProviderErrorKind.SERVER


def test_a_listing_killed_by_a_signal_raises_with_the_signal_name(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Python on Windows names SIGTERM, but not SIGKILL.
    _probe_exits(monkeypatch, _PARTIAL_LIST, -15)
    with pytest.raises(ProviderError) as raised:
        OPENVINO.device_targets(BINARY)
    assert str(raised.value) == _expected("was stopped by signal 15 (SIGTERM)")


def test_a_listing_names_an_unknown_signal_as_unknown(monkeypatch: pytest.MonkeyPatch) -> None:
    _probe_exits(monkeypatch, "", -250)
    with pytest.raises(ProviderError, match=r"signal 250 \(unknown signal\)") as raised:
        OPENVINO.device_targets(BINARY)
    assert str(raised.value).endswith("The probe reported: (nothing)")


def test_the_listing_probe_is_bounded_and_merges_stderr(monkeypatch: pytest.MonkeyPatch) -> None:
    seen = _probe_exits(monkeypatch, _PARTIAL_LIST, 0)
    OPENVINO.device_targets(BINARY)
    assert seen == [{"timeout_s": 60.0, "kill_wait_s": 5.0, "merge_stderr": True}]


def test_a_gpu_launch_does_not_plan_from_a_listing_that_crashed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _probe_exits(monkeypatch, _PARTIAL_LIST, 139)
    with pytest.raises(ProviderError, match=r"exited with status 139"):
        _argv(RoleTarget.GPU)


_P, _A, _U = Presence.PRESENT, Presence.ABSENT, Presence.UNKNOWN
_ALL = frozenset({RoleTarget.CPU, RoleTarget.GPU, RoleTarget.NPU})


@pytest.mark.parametrize(
    ("graphics", "npu", "offered"),
    [
        (_A, _A, frozenset()),
        (_P, _A, frozenset({RoleTarget.CPU, RoleTarget.GPU})),
        (_A, _P, frozenset({RoleTarget.CPU, RoleTarget.NPU})),
        (_P, _P, _ALL),
        (_U, _A, frozenset({RoleTarget.CPU, RoleTarget.GPU})),
        (_A, _U, frozenset({RoleTarget.CPU, RoleTarget.NPU})),
        (_U, _U, _ALL),
    ],
)
def test_the_rule_offers_the_cpu_only_beside_an_intel_device(
    graphics: Presence, npu: Presence, offered: frozenset[RoleTarget]
) -> None:
    assert OpenvinoAdapter.offered_targets(graphics, npu) == offered


def _installed(monkeypatch: pytest.MonkeyPatch, binary: Path, listing: str) -> list[Path]:
    runs: list[Path] = []

    def listed(path: Path) -> tuple[ListedDevice, ...]:
        runs.append(path)
        return parse_devices(listing)

    monkeypatch.setattr(OpenvinoAdapter, "_installed_tool", lambda _self: binary)
    monkeypatch.setattr(OpenvinoAdapter, "_listed", staticmethod(listed))
    return runs


def test_gate_an_installed_runtime_with_no_intel_device_refuses_a_host_that_cannot_tell(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _installed(monkeypatch, BINARY, "Available devices:\n")
    gate = OPENVINO.host_gate(_host("no-accel-linux"))
    assert (gate.ok, gate.reason) == (False, NO_INTEL_DEVICE_LISTED)


def test_gate_an_installed_runtime_with_no_intel_device_refuses_an_intel_host(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _installed(monkeypatch, BINARY, "Available devices:\n")
    gate = OPENVINO.host_gate(_linux(display=(INTEL,), accel=[]))
    assert (gate.ok, gate.reason) == (False, NO_INTEL_DEVICE_LISTED)


def test_gate_an_installed_runtime_that_lists_intel_graphics_offers_a_host_that_cannot_tell(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _installed(monkeypatch, BINARY, ONE_GPU_LIST)
    gate = OPENVINO.host_gate(_host("no-accel-linux"))
    assert (gate.ok, gate.known) == (True, True)


def test_gate_a_runtime_that_is_not_installed_leaves_the_host_reading(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(OpenvinoAdapter, "_installed_tool", lambda _self: None)
    gate = OPENVINO.host_gate(_host("no-accel-linux"))
    assert (gate.ok, gate.known) == (True, False)


@pytest.mark.parametrize(
    "failure",
    [ProviderError("two builds for the pin"), PermissionError("engines folder unreadable")],
    ids=["two-builds", "unreadable"],
)
def test_gate_a_store_that_cannot_name_the_runtime_leaves_the_host_reading(
    monkeypatch: pytest.MonkeyPatch, failure: Exception
) -> None:
    def broken(*_args: object) -> Path:
        raise failure

    monkeypatch.setattr("lilbee.providers.fleet.engines.choice.store_tool", broken)
    gate = OPENVINO.host_gate(_host("no-accel-linux"))
    assert (gate.ok, gate.known) == (True, False)


def test_gate_a_host_reading_that_refuses_never_runs_the_runtime(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runs = _installed(monkeypatch, BINARY, ONE_GPU_LIST)
    assert not OPENVINO.host_gate(_linux(display=(NVIDIA,), accel=[])).ok
    assert runs == []


@pytest.mark.parametrize(
    "failure",
    [
        ProviderError("exited with status 139"),
        subprocess.TimeoutExpired("llama-server", 60.0),
        PermissionError("not executable"),
    ],
    ids=["exit-status", "timeout", "no-exec"],
)
def test_gate_a_list_that_fails_leaves_the_host_reading(
    monkeypatch: pytest.MonkeyPatch, failure: Exception
) -> None:
    def crashed(_binary: Path) -> tuple[ListedDevice, ...]:
        raise failure

    monkeypatch.setattr(OpenvinoAdapter, "_installed_tool", lambda _self: BINARY)
    monkeypatch.setattr(OpenvinoAdapter, "_listed", staticmethod(crashed))
    gate = OPENVINO.host_gate(_host("no-accel-linux"))
    assert (gate.ok, gate.known) == (True, False)


def test_gate_the_list_of_one_build_runs_once(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    binary = tmp_path / "llama-server"
    binary.write_bytes(b"one")
    runs = _installed(monkeypatch, binary, ONE_GPU_LIST)
    host = _linux(display=(INTEL,), accel=[])
    assert OPENVINO.host_gate(host).ok and OPENVINO.host_gate(host).ok
    assert runs == [binary]
    binary.write_bytes(b"a new build")
    assert OPENVINO.host_gate(host).ok
    assert runs == [binary, binary]


@pytest.fixture(autouse=True)
def _fresh_listing_cache() -> None:
    openvino._listing_cache.clear()


def _past_the_ttl() -> None:
    """Age every kept device list beyond its time to live."""
    openvino._listing_cache.expire(time.monotonic() + openvino._LISTING_TTL_S + 1)


def _build(tmp_path: Path) -> Path:
    binary = tmp_path / "llama-server"
    binary.write_bytes(b"one")
    return binary


def test_gate_a_runtime_installed_after_a_refusal_is_read_again_within_a_ttl(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    binary = _build(tmp_path)
    shown = ["Available devices:\n"]
    runs: list[Path] = []

    def listed(path: Path) -> tuple[ListedDevice, ...]:
        runs.append(path)
        return parse_devices(shown[0])

    monkeypatch.setattr(OpenvinoAdapter, "_installed_tool", lambda _self: binary)
    monkeypatch.setattr(OpenvinoAdapter, "_listed", staticmethod(listed))
    host = _host("no-accel-linux")
    assert not OPENVINO.host_gate(host).ok
    shown[0] = ONE_GPU_LIST
    assert not OPENVINO.host_gate(host).ok
    assert len(runs) == 1
    _past_the_ttl()
    assert OPENVINO.host_gate(host).ok
    assert len(runs) == 2


@pytest.mark.parametrize(
    "failure",
    [ProviderError("exited with status 139"), subprocess.TimeoutExpired("llama-server", 60.0)],
    ids=["exit-status", "timeout"],
)
def test_a_cpu_launch_whose_device_list_fails_still_starts(
    monkeypatch: pytest.MonkeyPatch, failure: Exception
) -> None:
    def crashed(_binary: Path) -> tuple[ListedDevice, ...]:
        raise failure

    monkeypatch.setattr(OpenvinoAdapter, "_listed", staticmethod(crashed))
    assert _argv(RoleTarget.CPU)[1] == "GGML_OPENVINO_DEVICE=CPU"


def test_a_cpu_launch_reads_the_list_that_the_gate_kept(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    binary = _build(tmp_path)
    runs = _installed(monkeypatch, binary, ONE_GPU_LIST)
    assert OPENVINO.host_gate(_host("no-accel-linux")).ok
    request = replace(_request(RoleTarget.CPU), binary=binary)
    spec = OPENVINO.role_spec(WorkerRole.CHAT, None, None)
    assert OPENVINO.launch_argv(spec, request)[1] == "GGML_OPENVINO_DEVICE=CPU"
    assert runs == [binary]


def test_gate_a_list_that_fails_runs_once_within_a_ttl(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    binary = _build(tmp_path)
    runs: list[Path] = []

    def hung(path: Path) -> tuple[ListedDevice, ...]:
        runs.append(path)
        raise subprocess.TimeoutExpired("llama-server", 60.0)

    monkeypatch.setattr(OpenvinoAdapter, "_installed_tool", lambda _self: binary)
    monkeypatch.setattr(OpenvinoAdapter, "_listed", staticmethod(hung))
    host = _host("no-accel-linux")
    assert [OPENVINO.host_gate(host).known for _ in range(3)] == [False, False, False]
    assert len(runs) == 1
    _past_the_ttl()
    assert not OPENVINO.host_gate(host).known
    assert len(runs) == 2


def test_gate_a_binary_rebuilt_with_a_new_mtime_is_listed_again(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    binary = _build(tmp_path)
    runs = _installed(monkeypatch, binary, ONE_GPU_LIST)
    host = _linux(display=(INTEL,), accel=[])
    assert OPENVINO.host_gate(host).ok
    stamp = binary.stat()
    os.utime(binary, ns=(stamp.st_atime_ns, stamp.st_mtime_ns + 5_000_000_000))
    assert binary.stat().st_size == stamp.st_size
    assert OPENVINO.host_gate(host).ok
    assert runs == [binary, binary]


def test_gate_a_binary_rebuilt_with_a_new_size_is_listed_again(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    binary = _build(tmp_path)
    runs = _installed(monkeypatch, binary, ONE_GPU_LIST)
    host = _linux(display=(INTEL,), accel=[])
    assert OPENVINO.host_gate(host).ok
    stamp = binary.stat()
    binary.write_bytes(b"a longer build")
    os.utime(binary, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
    assert binary.stat().st_mtime_ns == stamp.st_mtime_ns
    assert OPENVINO.host_gate(host).ok
    assert runs == [binary, binary]


def test_gate_a_binary_that_cannot_be_stat_is_listed_on_each_call_and_not_kept(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    missing = tmp_path / "no-such-llama-server"
    runs = _installed(monkeypatch, missing, ONE_GPU_LIST)
    host = _linux(display=(INTEL,), accel=[])
    assert OPENVINO.host_gate(host).ok
    assert OPENVINO.host_gate(host).ok
    assert runs == [missing, missing]


def test_gate_no_intel_graphics_and_an_unreadable_npu_list_gives_the_npu_reason() -> None:
    host = _linux(display=(NVIDIA,), accel=None)
    gate = OPENVINO.host_gate(host)
    assert (gate.ok, gate.known) == (True, False)
    assert host.npu_reason
    assert gate.reason == host.npu_reason
    assert gate.reason != openvino._GRAPHICS_UNREAD
