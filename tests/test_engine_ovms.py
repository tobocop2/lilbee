"""The OpenVINO Model Server adapter: gate, launch argv, routes and the rerank shape."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from lilbee.app import engine_service
from lilbee.catalog import runnable
from lilbee.catalog.runnable import session_host
from lilbee.catalog.types import ModelFormat
from lilbee.core.config import cfg
from lilbee.core.config.enums import KvCacheType
from lilbee.providers.base import ProviderError, ProviderErrorKind
from lilbee.providers.fleet import engine_diagnostics, host_caps, planning
from lilbee.providers.fleet.engine_record import PACKAGES_URL
from lilbee.providers.fleet.engines import choice, ovms, proof
from lilbee.providers.fleet.engines.base import (
    PORT_SLOT,
    EngineName,
    LaunchRequest,
    RerankShape,
    UserInstalled,
)
from lilbee.providers.fleet.engines.ovms import OVMS
from lilbee.providers.fleet.host_caps import HostCaps
from lilbee.providers.fleet.memory_types import MemoryRequest
from lilbee.providers.fleet.model_memory import UNKNOWN_SIZE_RESERVE_BYTES
from lilbee.providers.roles import RoleTarget, WorkerRole
from tests._archives import Member, make_pack
from tests._published import publish, row_for

BINARY = Path("/engines/bin/ovms")
MODEL = Path("/models/bge-base-en-v1.5-int8-ov")
IR_REPO = "OpenVINO/bge-base-en-v1.5-int8-ov"
INSTALL_DOCS = (
    "https://docs.openvino.ai/2026/model-server/ovms_docs_deploying_server_baremetal.html"
)
"""The upstream install page; its Ubuntu 24 steps unpack the 2026.4.1 archive and put
``ovms/bin`` on PATH."""
INTEL = 0x8086
NVIDIA = 0x10DE


def _host(
    system: str = "Linux", machine: str = "x86_64", display: tuple[int, ...] = ()
) -> HostCaps:
    return host_caps.collect(
        system=system, machine=machine, cpu_info={}, nvidia=None, display_vendors=display
    )


def _request(target: RoleTarget = RoleTarget.CPU) -> LaunchRequest:
    return LaunchRequest(
        binary=BINARY,
        model_path=MODEL,
        devices=(),
        n_gpu_layers=99,
        slots=1,
        ctx_per_slot=2048,
        target=target,
    )


def _argv(role: WorkerRole, target: RoleTarget = RoleTarget.CPU) -> list[str]:
    return OVMS.launch_argv(OVMS.role_spec(role, None, None), _request(target))


def test_the_adapter_ships_in_the_choice_table() -> None:
    assert choice.ADAPTERS[EngineName.OVMS] is OVMS


def test_the_engine_loads_openvino_ir_and_serves_four_roles() -> None:
    assert OVMS.formats == {ModelFormat.OPENVINO}
    assert OVMS.served_roles == {
        WorkerRole.CHAT,
        WorkerRole.EMBED,
        WorkerRole.RERANK,
        WorkerRole.VISION,
    }


def test_the_http_port_is_rest_port_and_the_grpc_port_is_not_set() -> None:
    argv = _argv(WorkerRole.CHAT)
    assert argv[argv.index("--rest_port") + 1] == PORT_SLOT
    assert "--port" not in argv


def test_each_role_names_its_task() -> None:
    tasks = {
        role: (lambda a: a[a.index("--task") + 1])(_argv(role))
        for role in (WorkerRole.CHAT, WorkerRole.EMBED, WorkerRole.RERANK, WorkerRole.VISION)
    }
    assert tasks == {
        WorkerRole.CHAT: "text_generation",
        WorkerRole.EMBED: "embeddings",
        WorkerRole.RERANK: "rerank",
        WorkerRole.VISION: "text_generation",
    }


def test_the_vision_role_launches_as_a_text_generation_server() -> None:
    spec = OVMS.role_spec(WorkerRole.VISION, None, None)
    assert spec.extra_args == ("--task", "text_generation")


def test_the_launch_binds_loopback_and_serves_the_one_model_name() -> None:
    argv = _argv(WorkerRole.EMBED)
    assert argv[0] == str(BINARY)
    assert argv[argv.index("--model_path") + 1] == str(MODEL)
    assert argv[argv.index("--model_name") + 1] == "default_model"
    assert argv[argv.index("--rest_bind_address") + 1] == "127.0.0.1"


def test_a_chat_launch_caps_the_sequences_at_the_slots() -> None:
    request = LaunchRequest(
        binary=BINARY,
        model_path=MODEL,
        devices=(),
        n_gpu_layers=0,
        slots=3,
        ctx_per_slot=2048,
        target=RoleTarget.CPU,
    )
    argv = OVMS.launch_argv(OVMS.role_spec(WorkerRole.CHAT, None, None), request)
    assert argv[argv.index("--max_num_seqs") + 1] == "3"


@pytest.mark.parametrize("role", [WorkerRole.EMBED, WorkerRole.RERANK])
def test_an_encoder_launch_sets_no_sequence_cap(role: WorkerRole) -> None:
    assert "--max_num_seqs" not in _argv(role)


@pytest.mark.parametrize("role", [WorkerRole.CHAT, WorkerRole.EMBED, WorkerRole.RERANK])
def test_no_launch_sets_a_cache_size_or_a_plugin_config(role: WorkerRole) -> None:
    argv = _argv(role)
    assert "--cache_size" not in argv
    assert "--plugin_config" not in argv


def test_the_target_sets_the_device() -> None:
    cpu = _argv(WorkerRole.CHAT, RoleTarget.CPU)
    gpu = _argv(WorkerRole.CHAT, RoleTarget.GPU)
    assert cpu[cpu.index("--target_device") + 1] == "CPU"
    assert gpu[gpu.index("--target_device") + 1] == "GPU"


def test_a_role_the_engine_does_not_serve_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(type(OVMS), "served_roles", frozenset({WorkerRole.CHAT}))
    with pytest.raises(ProviderError):
        OVMS.role_spec(WorkerRole.VISION, None, None)


@pytest.mark.parametrize(("system", "machine"), [("Linux", "x86_64"), ("Windows", "AMD64")])
def test_the_gate_offers_x86_64_on_linux_and_windows(system: str, machine: str) -> None:
    gate = OVMS.host_gate(_host(system, machine))
    assert (gate.ok, gate.known) == (True, True)


def test_the_windows_pin_names_the_windows_licences_and_libraries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(runnable, "session_host", lambda: _host("Windows", "AMD64"))
    record = OVMS.pin_record()
    assert record["licenses"] == [f"{ovms._LICENCES[0]} AND LicenseRef-Microsoft-VC-Runtime"]
    assert record["libraries"] == ["openvino"]


@pytest.mark.parametrize(
    ("system", "machine", "licences", "libraries"),
    [
        ("Linux", "x86_64", ovms._LICENCES, ["openvino", "ovms_shared"]),
        ("Windows", "AMD64", ovms._WINDOWS_LICENCES, ["openvino"]),
    ],
)
def test_the_pin_record_holds_every_field_of_the_pin(
    monkeypatch: pytest.MonkeyPatch,
    system: str,
    machine: str,
    licences: list[str],
    libraries: list[str],
) -> None:
    host = _host(system, machine)
    asked: list[tuple[object, ...]] = []

    def digest(*args: object) -> str:
        asked.append(args)
        return "ab" * 32

    def platforms(*args: object) -> dict[str, object]:
        asked.append(args)
        return {"cell": {"url": "u"}}

    monkeypatch.setattr(runnable, "session_host", lambda: host)
    monkeypatch.setattr(ovms, "pack_digest", digest)
    monkeypatch.setattr(ovms, "pack_platforms", platforms)
    assert OVMS.pin_record() == {
        "engine": "ovms",
        "version": "2026.4.1",
        "backend": "openvino",
        "sha256": "ab" * 32,
        "tool": "ovms",
        "launch": [
            "{binary}",
            "--model_path",
            "{model}",
            "--model_name",
            "default_model",
            "--rest_port",
            PORT_SLOT,
        ],
        "platforms": {"cell": {"url": "u"}},
        "memory": {"sizing": None, "rule": None},
        "licenses": licences,
        "libraries": libraries,
    }
    assert asked == [("ovms", "2026.4.1", host, "openvino")] * 2


def test_the_gate_names_the_platform_it_refuses_in_full() -> None:
    gate = OVMS.host_gate(_host("Darwin", "arm64"))
    assert (gate.ok, gate.known) == (False, True)
    assert gate.reason == "OpenVINO Model Server is not offered on macos arm64."


@pytest.mark.parametrize(("system", "machine"), [("Plan9", "x86_64"), ("Linux", "mips")])
def test_a_host_with_one_unread_half_is_unknown(system: str, machine: str) -> None:
    gate = OVMS.host_gate(_host(system, machine))
    assert gate.known is False


def test_the_linux_pin_names_the_linux_licences_and_libraries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(runnable, "session_host", lambda: _host())
    record = OVMS.pin_record()
    assert record["licenses"] == ovms._LICENCES
    assert record["libraries"] == ["openvino", "ovms_shared"]


@pytest.mark.parametrize(("system", "machine"), [("Darwin", "arm64"), ("Windows", "ARM64")])
def test_the_gate_refuses_another_platform_in_user_words(system: str, machine: str) -> None:
    gate = OVMS.host_gate(_host(system, machine))
    assert not gate.ok
    assert gate.reason.startswith("OpenVINO Model Server is not offered on ")


def test_an_unread_platform_is_unknown() -> None:
    gate = OVMS.host_gate(
        host_caps.collect(system="Plan9", machine="mips", cpu_info={}, nvidia=None)
    )
    assert gate.known is False


def test_the_targets_follow_the_graphics_cards_of_the_host(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(runnable, "session_host", lambda: _host(display=(INTEL,)))
    assert OVMS.device_targets(BINARY) == {RoleTarget.CPU, RoleTarget.GPU}
    monkeypatch.setattr(runnable, "session_host", lambda: _host(display=(NVIDIA,)))
    assert OVMS.device_targets(BINARY) == {RoleTarget.CPU}


def test_the_swap_entry_checks_the_ready_route_and_names_the_model() -> None:
    extras = OVMS.swap_extras(None)  # type: ignore[arg-type]
    assert extras == {"checkEndpoint": "/v2/health/ready", "useModelName": "default_model"}


def test_the_rerank_profile_uses_the_cohere_shape_under_v3() -> None:
    profile = OVMS.request_profile(WorkerRole.RERANK)
    assert (profile.rerank_path, profile.rerank_shape) == ("/v3/rerank", RerankShape.DOCUMENTS)
    assert profile.rerank_model == "default_model"
    assert profile.batch_limit == 100


def test_the_other_roles_have_no_rerank_route() -> None:
    assert OVMS.request_profile(WorkerRole.EMBED).rerank_path is None
    assert OVMS.request_profile(WorkerRole.CHAT).rerank_path is None


@pytest.fixture
def no_pack(monkeypatch: pytest.MonkeyPatch) -> None:
    """The record holds no ovms row for the host."""
    monkeypatch.setattr(ovms, "pack_digest", lambda *a: None)
    monkeypatch.setattr(ovms, "pack_platforms", lambda *a: {})


@pytest.mark.parametrize(
    ("system", "machine", "cells", "suffix", "min_os"),
    [
        ("Linux", "x86_64", ["linux-x86_64-openvino"], "tar.gz", "2.35"),
        ("Windows", "AMD64", ["windows-x86_64-openvino"], "zip", None),
        ("Linux", "aarch64", [], None, None),
        ("Darwin", "arm64", [], None, None),
        ("Windows", "ARM64", [], None, None),
    ],
)
def test_the_shipped_record_names_the_ovms_pack_for_linux_and_windows_x86_64_hosts_only(
    monkeypatch: pytest.MonkeyPatch,
    system: str,
    machine: str,
    cells: list[str],
    suffix: str | None,
    min_os: str | None,
) -> None:
    monkeypatch.setattr(runnable, "session_host", lambda: _host(system, machine))
    record = OVMS.pin_record()
    assert list(record["platforms"]) == cells
    if not cells:
        assert record["sha256"] is None
        return
    (row,) = record["platforms"].values()
    assert row["url"].rsplit("/", 1)[1] == f"ovms-2026.4.1-1-{cells[0]}.{suffix}"
    assert row["url"].startswith(PACKAGES_URL)
    assert record["sha256"] == row["sha256"]
    assert row["min_os"] == min_os


def test_the_pin_record_without_a_table_row_has_no_digest_but_names_its_licences(
    no_pack: None,
) -> None:
    record = OVMS.pin_record()
    assert (record["sha256"], record["platforms"]) == (None, {})
    assert record["licenses"] == ovms._LICENCES
    assert record["libraries"] == ["openvino", "ovms_shared"]


def test_the_pin_record_of_a_published_pack_carries_its_row(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    row = {"url": "https://example.test/o.whl", "sha256": "ab" * 32, "size": 1, "min_os": "2.35"}
    cell = "linux-x86_64-openvino"
    monkeypatch.setattr(runnable, "session_host", lambda: _host())
    monkeypatch.setattr(ovms, "pack_digest", lambda *a: "ab" * 32)
    monkeypatch.setattr(ovms, "pack_platforms", lambda *a: {cell: row})
    record = OVMS.pin_record()
    assert record["sha256"] == "ab" * 32
    assert record["platforms"] == {cell: row}
    assert choice.pin_lock(record).libraries == ("openvino", "ovms_shared")


def test_the_pinned_licences_are_one_expression_the_install_check_permits() -> None:
    from lilbee.providers.fleet.engine_store import NOTICE_RULES, licence_permitted

    (expression,) = ovms._LICENCES
    notices = frozenset(rule.file for rule in NOTICE_RULES.values())
    assert licence_permitted(expression, notices)
    assert not licence_permitted(expression)


def test_the_engine_is_one_the_user_installs() -> None:
    assert isinstance(OVMS, UserInstalled)
    assert OVMS.install_docs_url == INSTALL_DOCS
    assert INSTALL_DOCS in OVMS.install_hint


def test_an_ovms_on_path_is_the_binary(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ovms.shutil, "which", lambda name: str(BINARY))
    assert OVMS.binary() == BINARY
    assert OVMS.identity(BINARY) == f"ovms 2026.4.1 {BINARY}"


def test_a_pack_in_the_store_is_the_binary_before_one_on_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    packed = Path("/store/p/bin/ovms")
    host = _host()
    asked: list[tuple[str, str, object]] = []

    def find(record: dict[str, object], tool: str, at: object) -> Path:
        asked.append((str(record["engine"]), tool, at))
        return packed

    monkeypatch.setattr(runnable, "session_host", lambda: host)
    monkeypatch.setattr(choice, "store_tool", find)
    monkeypatch.setattr(ovms.shutil, "which", lambda name: str(BINARY))
    assert OVMS.binary() == packed
    assert len(asked) == 1
    engine, tool, at = asked[0]
    assert (engine, tool) == ("ovms", "ovms")
    assert at is host


def test_a_host_with_no_installed_pack_falls_back_to_the_binary_on_path(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The real store lookup finds no installed pack, so the server on PATH answers."""
    monkeypatch.setattr(cfg, "models_dir", tmp_path)
    monkeypatch.setattr(runnable, "session_host", lambda: _host())
    monkeypatch.setattr(ovms.shutil, "which", lambda name: str(BINARY))
    assert OVMS.binary() == BINARY


def test_the_lookup_asks_for_ovms(monkeypatch: pytest.MonkeyPatch) -> None:
    asked: list[str] = []
    monkeypatch.setattr(ovms.shutil, "which", lambda name: asked.append(name))
    assert OVMS.user_binary() is None
    assert asked == ["ovms"]


def test_a_missing_install_says_where_to_get_the_server(
    monkeypatch: pytest.MonkeyPatch, no_pack: None
) -> None:
    monkeypatch.setattr(runnable, "session_host", lambda: _host())
    monkeypatch.setattr(ovms.shutil, "which", lambda name: None)
    with pytest.raises(ProviderError) as exc:
        OVMS.binary()
    text = str(exc.value)
    assert text.startswith("The OpenVINO Model Server engine is not installed. ")
    assert INSTALL_DOCS in text
    assert "PATH" in text
    assert "LD_LIBRARY_PATH" in text
    assert "lilbee engine install" not in text


def test_a_missing_install_with_a_published_pack_says_to_run_the_install(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    row = {"url": "https://example.test/o.whl", "sha256": "ab" * 32, "size": 5, "min_os": "2.35"}
    monkeypatch.setattr(runnable, "session_host", lambda: _host())
    monkeypatch.setattr(ovms.shutil, "which", lambda name: None)
    monkeypatch.setattr(ovms, "pack_digest", lambda *a: "ab" * 32)
    monkeypatch.setattr(ovms, "pack_platforms", lambda *a: {"linux-x86_64-openvino": row})
    monkeypatch.setattr(choice, "store_tool", lambda record, tool, host: None)
    with pytest.raises(ProviderError, match="lilbee engine install ovms"):
        OVMS.binary()


def test_a_missing_install_is_not_found_for_the_callers(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ovms.shutil, "which", lambda name: None)
    with pytest.raises(ProviderError) as exc:
        OVMS.binary()
    assert exc.value.kind is ProviderErrorKind.NOT_FOUND


def test_an_ovms_on_path_counts_as_installed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ovms.shutil, "which", lambda name: str(BINARY))
    assert EngineName.OVMS in choice.installed_engines()
    monkeypatch.setattr(ovms.shutil, "which", lambda name: None)
    assert EngineName.OVMS not in choice.installed_engines()


def test_install_refuses_with_the_user_install_steps(
    monkeypatch: pytest.MonkeyPatch, no_pack: None
) -> None:
    monkeypatch.setattr(engine_service, "refresh_session_host", lambda: _host())
    with pytest.raises(engine_service.EngineRefusedError) as exc:
        engine_service.install("ovms")
    text = str(exc.value)
    assert "No pack of ovms is published yet." in text
    assert INSTALL_DOCS in text


def test_the_engine_row_says_install_it_yourself_with_its_docs_link(
    monkeypatch: pytest.MonkeyPatch, no_pack: None
) -> None:
    monkeypatch.setattr(runnable, "session_host", lambda: _host())
    monkeypatch.setattr(ovms.shutil, "which", lambda name: None)
    rows = {o.name: o for o in engine_service.engine_options(f"{IR_REPO}#openvino")}
    row = rows["ovms"]
    assert (row.installed, row.route, row.docs_url) == (
        False,
        engine_service.InstallRoute.BY_HAND,
        INSTALL_DOCS,
    )


def test_the_engine_row_of_a_published_pack_is_a_download(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    row = {"url": "https://example.test/o.whl", "sha256": "ab" * 32, "size": 5, "min_os": "2.35"}
    monkeypatch.setattr(runnable, "session_host", lambda: _host())
    monkeypatch.setattr(ovms.shutil, "which", lambda name: None)
    monkeypatch.setattr(ovms, "pack_digest", lambda *a: "ab" * 32)
    monkeypatch.setattr(ovms, "pack_platforms", lambda *a: {"linux-x86_64-openvino": row})
    rows = {o.name: o for o in engine_service.engine_options(f"{IR_REPO}#openvino")}
    assert rows["ovms"].route is engine_service.InstallRoute.DOWNLOAD


def _archive(root: Path, *, lib: bool = True) -> Path:
    """An unpacked release archive: ``ovms/bin/ovms`` and, when asked, ``ovms/lib``."""
    (root / "ovms" / "bin").mkdir(parents=True)
    if lib:
        (root / "ovms" / "lib").mkdir()
    binary = root / "ovms" / "bin" / "ovms"
    binary.write_text("", encoding="utf-8")
    return binary


def test_the_launch_env_puts_the_archive_lib_folder_on_the_library_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    binary = _archive(tmp_path)
    monkeypatch.delenv("LD_LIBRARY_PATH", raising=False)
    assert OVMS.runtime_env(binary) == {"LD_LIBRARY_PATH": str(tmp_path / "ovms" / "lib")}


def test_the_launch_env_follows_the_binary_it_is_given_not_the_one_on_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    given = _archive(tmp_path / "given")
    on_path = _archive(tmp_path / "on-path")
    monkeypatch.setattr(ovms.shutil, "which", lambda name: str(on_path))
    monkeypatch.delenv("LD_LIBRARY_PATH", raising=False)
    assert OVMS.runtime_env(given) == {"LD_LIBRARY_PATH": str(tmp_path / "given" / "ovms" / "lib")}


def test_the_launch_env_keeps_a_library_path_already_set(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    binary = _archive(tmp_path)
    monkeypatch.setenv("LD_LIBRARY_PATH", "/opt/other")
    expected = os.pathsep.join([str(tmp_path / "ovms" / "lib"), "/opt/other"])
    assert OVMS.runtime_env(binary) == {"LD_LIBRARY_PATH": expected}


def test_the_launch_env_follows_a_link_to_the_binary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    binary = _archive(tmp_path / "unpacked")
    link_dir = tmp_path / "links"
    link_dir.mkdir()
    link = link_dir / "ovms"
    link.symlink_to(binary)
    monkeypatch.delenv("LD_LIBRARY_PATH", raising=False)
    assert OVMS.runtime_env(link) == {
        "LD_LIBRARY_PATH": str(tmp_path / "unpacked" / "ovms" / "lib")
    }


def test_the_launch_env_is_empty_when_the_binary_has_no_lib_folder(tmp_path: Path) -> None:
    binary = _archive(tmp_path, lib=False)
    assert OVMS.runtime_env(binary) == {}


def test_the_engine_has_no_optional_features_to_probe() -> None:
    assert OVMS.arch_set(ModelFormat.OPENVINO, None, session_host()) is None
    probe = OVMS.discover_devices(BINARY)
    assert probe.devices == []
    assert not any(
        (
            OVMS.check_readback(BINARY),
            OVMS.supports_fit_target(BINARY),
            OVMS.supports_shared_kv(BINARY),
        )
    )
    assert OVMS.model_meta(MODEL) is None
    assert OVMS.assert_loadable("repo", "file", None) is None  # type: ignore[arg-type]
    assert OVMS.target_env(RoleTarget.CPU, 1) == {}


def test_the_window_of_the_folder_is_the_trained_window_of_a_chat_model(tmp_path: Path) -> None:
    (tmp_path / "config.json").write_text('{"max_position_embeddings": 32768}', encoding="utf-8")
    assert OVMS.chat_meta(tmp_path) == {"context_length": "32768"}
    assert OVMS.model_meta(tmp_path) is None


def test_a_folder_that_names_no_window_has_no_meta(tmp_path: Path) -> None:
    (tmp_path / "config.json").write_text('{"hidden_size": 8}', encoding="utf-8")
    assert OVMS.chat_meta(tmp_path) is None


_CONFIG = '{"num_hidden_layers": 1, "num_attention_heads": 1, "head_dim": 1}'


def test_the_memory_estimate_charges_the_weights_of_the_ir_folder(tmp_path: Path) -> None:
    (tmp_path / "openvino_model.xml").write_text("<net/>", encoding="utf-8")
    (tmp_path / "openvino_model.bin").write_bytes(b"\0" * 4096)
    (tmp_path / "config.json").write_text(_CONFIG, encoding="utf-8")
    request = MemoryRequest(
        model_path=tmp_path,
        ctx=2048,
        slots=1,
        gpu_layers=0,
        flash_attn=False,
        kv_cache_type=KvCacheType.F16,
    )
    estimate = OVMS.estimate_memory(request)
    assert estimate.size_known
    assert estimate.device_bytes >= 2 * 4096


def test_the_memory_estimate_of_a_vision_ir_folder_sums_its_parts_not_the_reserve(
    tmp_path: Path,
) -> None:
    for part in ("language", "text_embeddings", "vision_embeddings"):
        (tmp_path / f"openvino_{part}_model.xml").write_text("<net/>", encoding="utf-8")
        (tmp_path / f"openvino_{part}_model.bin").write_bytes(b"\0" * 4096)
    (tmp_path / "config.json").write_text(_CONFIG, encoding="utf-8")
    request = MemoryRequest(
        model_path=tmp_path,
        ctx=2048,
        slots=1,
        gpu_layers=0,
        flash_attn=False,
        kv_cache_type=KvCacheType.F16,
    )
    estimate = OVMS.estimate_memory(request)
    assert estimate.size_known
    assert 2 * 3 * 4096 <= estimate.device_bytes < UNKNOWN_SIZE_RESERVE_BYTES


def test_the_proof_table_lists_every_device_but_the_cpu_as_not_run() -> None:
    devices = ("Intel integrated graphics", "Intel Arc graphics", "Intel NPU")
    assert proof.experimental_devices("ovms", "linux-x86_64-openvino") == devices
    assert proof.experimental_devices("ovms", "windows-x86_64-openvino") == (
        "Intel integrated graphics on Windows",
        "Intel Arc graphics on Windows",
        "Intel NPU on Windows",
    )
    assert not proof.is_proven("ovms")


def test_rerank_bodies_and_scores_follow_the_shape() -> None:
    profile = OVMS.request_profile(WorkerRole.RERANK)
    assert profile.rerank_body("q", ["a", "b"]) == {
        "query": "q",
        "documents": ["a", "b"],
        "top_n": 2,
        "model": "default_model",
    }
    payload = {
        "results": [{"index": 1, "relevance_score": 0.7}, {"index": 0, "relevance_score": 0.2}]
    }
    assert profile.rerank_scores(payload) == {0: 0.2, 1: 0.7}


def test_an_installed_ir_folder_is_placeable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "openvino_model.xml").write_bytes(b"x" * 100)
    (tmp_path / "openvino_model.bin").write_bytes(b"y" * 900)
    monkeypatch.setattr(planning.engine_params, "resolve_model_path", lambda _ref: tmp_path)
    assert planning._role_weights_bytes(WorkerRole.CHAT, "org/ir#openvino") == 1000
    assert planning.role_model_placeable(WorkerRole.CHAT, "org/ir#openvino", 0, engine=OVMS)


_INTERNVL2_FILES = (
    "openvino_language_model",
    "openvino_vision_embeddings_model",
    "openvino_text_embeddings_model",
    "openvino_tokenizer",
    "openvino_detokenizer",
)


def _vision_folder(root: Path) -> Path:
    """A folder with the file names of OpenVINO/InternVL2-1B-int4-ov: no ``openvino_model`` pair."""
    for stem in _INTERNVL2_FILES:
        (root / f"{stem}.xml").write_bytes(b"x" * 10)
        (root / f"{stem}.bin").write_bytes(b"y" * 100)
    return root


def test_an_installed_vision_ir_folder_is_placeable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(planning.engine_params, "resolve_model_path", lambda _ref: tmp_path)
    _vision_folder(tmp_path)
    ref = "org/vision#openvino"
    assert planning._role_weights_bytes(WorkerRole.VISION, ref) == 3 * 110
    assert planning.role_model_placeable(WorkerRole.VISION, ref, 0, engine=OVMS)


def _ldd_without(monkeypatch: pytest.MonkeyPatch, program: str, *libraries: str) -> list[str]:
    """``ldd`` reports *libraries* as missing for *program*; returns each call's search path."""
    searched: list[str] = []

    def ldd(binary: Path, env: dict[str, str]) -> str:
        if binary.name != program:
            return "\tlibc.so.6 => /usr/lib/libc.so.6 (0x1)\n"
        searched.append(env.get("LD_LIBRARY_PATH", ""))
        missing = "".join(f"\t{library} => not found\n" for library in libraries)
        return f"{missing}\tlibc.so.6 => /usr/lib/libc.so.6 (0x1)\n"

    monkeypatch.setattr(engine_diagnostics, "ldd_output", ldd)
    return searched


def test_an_install_names_the_library_the_engine_lacks_and_its_arch_package(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    host = _host()
    monkeypatch.setattr(runnable, "session_host", lambda: host)
    monkeypatch.setattr(engine_service, "refresh_session_host", lambda: host)
    monkeypatch.setattr(engine_service, "install_tool", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(cfg, "models_dir", tmp_path / "models")
    monkeypatch.setattr(
        engine_diagnostics.platform,
        "freedesktop_os_release",
        lambda: {"ID": "manjaro", "ID_LIKE": "arch"},
    )
    row = row_for(EngineName.OVMS)
    libraries = [Member(f"lib/lib{name}.so", "lib") for name in OVMS.pack_libraries(host.os)]
    pack = tmp_path / "ovms.tar.gz"
    publish(monkeypatch, EngineName.OVMS, make_pack(pack, tool="ovms", extra=libraries, row=row))
    lacked = ("libssl.so.3", "libxml2.so.2", "libcrypto.so.3")
    searched = _ldd_without(monkeypatch, "ovms", *lacked)

    built = engine_service.install("ovms", pack)

    assert built.note.endswith(
        "This computer does not have the libraries libssl.so.3, libxml2.so.2, libcrypto.so.3, "
        "which the engine needs. Install the packages openssl-3, libxml2-legacy "
        "(sudo pacman -S openssl-3 libxml2-legacy)."
    )
    assert searched and searched[0].split(os.pathsep)[0].endswith("lib")
