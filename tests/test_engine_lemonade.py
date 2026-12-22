"""The Lemonade adapter: XDNA2 gate, role folders, model link, swap entry, proof rows."""

from __future__ import annotations

import hashlib
import io
import json
import os
import socket
import subprocess
import sys
import zipfile
from dataclasses import replace
from pathlib import Path

import pytest

from lilbee.app import engine_service
from lilbee.catalog import runnable, xdna
from lilbee.catalog.download import download_model
from lilbee.catalog.types import ModelFormat, ModelTask
from lilbee.core.config import cfg
from lilbee.providers.base import ProviderError, ProviderErrorKind
from lilbee.providers.engine_params import resolve_chat_ctx
from lilbee.providers.fleet import (
    engine_index,
    engine_manifest,
    engine_store,
    engine_update,
    host_caps,
    model_memory,
)
from lilbee.providers.fleet.engines import LLAMA, choice, lemonade, proof
from lilbee.providers.fleet.engines.base import PORT_SLOT, EngineName, LaunchRequest
from lilbee.providers.fleet.engines.lemonade import LEMONADE
from lilbee.providers.fleet.engines.lemonade_models import parse_models
from lilbee.providers.fleet.host_caps import HostCaps, HostOS
from lilbee.providers.fleet.launch import InstanceLaunch
from lilbee.providers.fleet.memory_types import (
    KvCacheType,
    MemoryEstimate,
    MemoryKind,
    MemoryRequest,
)
from lilbee.providers.fleet.swap_config import build_swap_config
from lilbee.providers.roles import RoleTarget, WorkerRole

FIXTURES = Path(__file__).parent / "fixtures" / "host_caps"
LEMONADE_REPLIES = Path(__file__).parent / "fixtures" / "lemonade"
PINNED = json.loads(
    (Path(__file__).parent / "fixtures" / "engine_model_lists" / "lemonade-pinned.json").read_text(
        encoding="utf-8"
    )
)
BINARY = Path("/engines/bin/lemond")
GIB = 1024**3


def _a_mebibyte_a_token(request: MemoryRequest) -> MemoryEstimate:
    bytes_held = request.ctx * request.slots * 1024**2
    return MemoryEstimate(
        kind=MemoryKind.SIZED, device_bytes=bytes_held, host_bytes=0, shared_bytes=bytes_held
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


MODES = {
    WorkerRole.CHAT: "chat",
    WorkerRole.EMBED: "embeddings",
}
TAGS = {WorkerRole.CHAT: "qwen3:0.6b", WorkerRole.EMBED: "embed-gemma:300m"}
TASKS = {WorkerRole.CHAT: ModelTask.CHAT, WorkerRole.EMBED: ModelTask.EMBEDDING}


def _request(model: Path, replica: int = 0, slots: int = 1, ctx: int = 2048) -> LaunchRequest:
    return LaunchRequest(
        binary=BINARY,
        model_path=model,
        devices=(),
        n_gpu_layers=0,
        slots=slots,
        ctx_per_slot=ctx,
        replica=replica,
    )


def _launch(
    role: WorkerRole = WorkerRole.CHAT,
    model: Path | None = None,
    replica: int = 0,
    slots: int = 1,
) -> list[str]:
    ticket = model or xdna.write_ticket(cfg.models_dir, TAGS[role], TASKS[role])
    request = _request(ticket, replica, slots)
    return LEMONADE.launch_argv(LEMONADE.role_spec(role, None, None), request)


def _config_file(role: WorkerRole, name: str, replica: int = 0) -> dict[str, object]:
    path = lemonade.role_dir(role, replica) / "config" / name
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.fixture(autouse=True)
def _data_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cfg, "models_dir", tmp_path / "models")


@pytest.fixture(autouse=True)
def _npu_session(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(runnable, "session_host", lambda: _host("amd-xdna2-linux"))


def test_lemonade_is_the_one_engine_with_a_silent_prefill() -> None:
    """lemond pings only once flm answers, so its chat bound starts at the first frame."""
    silent = {
        name
        for name, adapter in choice.ADAPTERS.items()
        for role in adapter.served_roles
        if adapter.request_profile(role).silent_prefill
    }
    assert silent == {EngineName.LEMONADE}


def test_b1_an_xdna2_host_passes() -> None:
    gate = LEMONADE.host_gate(_host("amd-xdna2-linux"))
    assert (gate.ok, gate.known, gate.auto_selectable) == (True, True, True)
    assert gate.lists_models


def test_b1_a_host_with_no_npu_runs_on_gpu_or_cpu_and_is_never_automatic() -> None:
    gate = LEMONADE.host_gate(_host("no-accel-linux"))
    assert (gate.ok, gate.known, gate.auto_selectable) == (True, False, False)
    assert not gate.lists_models
    assert gate.reason == "This computer has no amd NPU. Lemonade runs on the GPU or CPU here."
    assert gate.hidden_text == "This computer has no amd NPU. These models need an AMD XDNA2 NPU."


OLDER_XDNA = host_caps.collect(
    system="Linux",
    machine="x86_64",
    cpu_info={},
    nvidia=None,
    accel_devices=[("0x1022", "0x1502")],
)


def test_b1_an_older_xdna_npu_runs_on_gpu_or_cpu_and_is_never_automatic() -> None:
    gate = LEMONADE.host_gate(OLDER_XDNA)
    assert (gate.ok, gate.known, gate.auto_selectable) == (True, False, False)
    assert not gate.lists_models


def test_an_older_xdna_npu_targets_the_gpu_and_the_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(runnable, "session_host", lambda: OLDER_XDNA)
    assert lemonade.uses_npu(OLDER_XDNA) is False
    assert LEMONADE.device_targets(BINARY) == {RoleTarget.GPU, RoleTarget.CPU}


def test_an_older_xdna_npu_registers_the_llamacpp_recipe(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(runnable, "session_host", lambda: OLDER_XDNA)
    _launch(WorkerRole.CHAT)
    entry = _config_file(WorkerRole.CHAT, "user_models.json")["lilbee-chat"]
    assert entry["recipe"] == "llamacpp"


def test_a_windows_host_with_no_readable_npu_list_uses_the_npu_recipe(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """lilbee cannot read the NPU list on Windows, so the flm recipe stays."""
    windows = _host("windows-amd64")
    monkeypatch.setattr(runnable, "session_host", lambda: windows)
    assert lemonade.uses_npu(windows) is True
    assert LEMONADE.device_targets(BINARY) == {RoleTarget.NPU}


def test_b1_an_unread_generation_is_unknown_and_not_auto_selectable() -> None:
    gate = LEMONADE.host_gate(_host("amd-generation-unread-linux"))
    assert (gate.ok, gate.known, gate.auto_selectable) == (True, False, False)


def test_b1_windows_is_unknown_and_never_automatic() -> None:
    gate = LEMONADE.host_gate(_host("windows-amd64"))
    assert (gate.ok, gate.known, gate.auto_selectable) == (True, False, False)


def test_b1_a_mac_is_refused() -> None:
    gate = LEMONADE.host_gate(_host("mac-arm64"))
    assert not gate.ok
    assert "not offered on macos" in gate.reason


def test_b1_windows_on_arm_is_refused() -> None:
    caps = host_caps.collect(system="Windows", machine="arm64", cpu_info={}, nvidia=None)
    assert not LEMONADE.host_gate(caps).ok


def test_b3_the_engine_serves_chat_and_embed_on_the_npu() -> None:
    assert LEMONADE.served_roles == {WorkerRole.CHAT, WorkerRole.EMBED}
    assert LEMONADE.device_targets(BINARY) == {RoleTarget.NPU}
    assert LEMONADE.formats == {ModelFormat.XDNA}


def test_a_host_with_no_npu_targets_the_gpu_and_the_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(runnable, "session_host", lambda: _host("no-accel-linux"))
    assert LEMONADE.device_targets(BINARY) == {RoleTarget.GPU, RoleTarget.CPU}


@pytest.mark.parametrize("role", [WorkerRole.CHAT, WorkerRole.EMBED])
def test_a_host_with_no_npu_registers_the_llamacpp_recipe(
    role: WorkerRole, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(runnable, "session_host", lambda: _host("no-accel-linux"))
    _launch(role)
    entry = _config_file(role, "user_models.json")[f"lilbee-{role.value}"]
    assert entry["recipe"] == "llamacpp"


@pytest.mark.parametrize("role", [WorkerRole.CHAT, WorkerRole.EMBED])
def test_an_npu_host_still_registers_the_flm_recipe(role: WorkerRole) -> None:
    _launch(role)
    entry = _config_file(role, "user_models.json")[f"lilbee-{role.value}"]
    assert entry["recipe"] == "flm"


def test_a_host_with_no_npu_checks_no_npu_device_and_reads_no_flm_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(runnable, "session_host", lambda: _host("no-accel-linux"))
    profile = LEMONADE.request_profile(WorkerRole.CHAT)
    assert profile.device_check is None
    assert profile.load_failure_check is None


def _pack_folder(*, with_lib: bool) -> Path:
    """A pack folder in the engine store, with a ``bin`` folder and maybe a ``lib`` folder."""
    pack = lemonade.engines_root(cfg.models_dir) / "lemonade" / "build" / "lemonade-pack"
    (pack / "bin").mkdir(parents=True)
    if with_lib:
        (pack / "lib").mkdir()
    return pack


def test_the_pack_lib_folder_leads_the_library_path(monkeypatch: pytest.MonkeyPatch) -> None:
    pack = _pack_folder(with_lib=True)
    monkeypatch.setenv("LD_LIBRARY_PATH", "/usr/lib/other")
    env = LEMONADE.runtime_env(pack / "bin" / "lemond")
    assert env == {"LD_LIBRARY_PATH": f"{pack.resolve() / 'lib'}{os.pathsep}/usr/lib/other"}


def test_the_pack_lib_folder_alone_is_the_library_path_when_the_variable_is_unset(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pack = _pack_folder(with_lib=True)
    monkeypatch.delenv("LD_LIBRARY_PATH", raising=False)
    env = LEMONADE.runtime_env(pack / "bin" / "lemond")
    assert env == {"LD_LIBRARY_PATH": str(pack.resolve() / "lib")}


def test_the_start_check_puts_the_pack_lib_folder_before_an_inherited_library_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pack = _pack_folder(with_lib=True)
    monkeypatch.setenv("LD_LIBRARY_PATH", "/usr/lib/other")
    started: list[dict[str, str]] = []

    def _run(argv: list[str], **kwargs: object) -> subprocess.CompletedProcess[bytes]:
        started.append(kwargs["env"])
        return subprocess.CompletedProcess(argv, 0)

    monkeypatch.setattr(engine_update.subprocess, "run", _run)
    engine_update.start_check(LEMONADE, pack / "bin" / "lemond")
    [env] = started
    assert env["LD_LIBRARY_PATH"].split(os.pathsep) == [
        str(pack.resolve() / "lib"),
        "/usr/lib/other",
    ]


def test_a_binary_with_no_lib_folder_adds_no_library_path() -> None:
    pack = _pack_folder(with_lib=False)
    assert LEMONADE.runtime_env(pack / "bin" / "lemond") == {}


def test_a_lemond_outside_the_engine_store_adds_no_library_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A user-installed ``lemond`` has system library folders beside it; none goes first."""
    (tmp_path / "usr" / "bin").mkdir(parents=True)
    (tmp_path / "usr" / "lib").mkdir()
    monkeypatch.setenv("LD_LIBRARY_PATH", "/usr/lib/other")
    assert LEMONADE.runtime_env(tmp_path / "usr" / "bin" / "lemond") == {}


def test_the_record_names_the_pack_licences_and_the_linux_library() -> None:
    record = LEMONADE.pin_record()
    assert record["licenses"] == ["Apache-2.0 AND MIT AND BSD-3-Clause AND ISC AND curl"]
    assert record["libraries"] == ["drm_amdgpu"]


def test_only_the_linux_pack_names_a_library() -> None:
    assert LEMONADE.pack_libraries(HostOS.WINDOWS) == ()
    assert LEMONADE.pack_libraries(HostOS.LINUX) == ["drm_amdgpu"]


def test_b3_rerank_is_refused_because_no_npu_recipe_serves_it() -> None:
    with pytest.raises(ProviderError, match="does not serve"):
        LEMONADE.role_spec(WorkerRole.RERANK, None, None)


@pytest.mark.parametrize(
    ("host", "kind"),
    [("amd-xdna2-linux", MemoryKind.FIXED_RESERVE), ("no-accel-linux", MemoryKind.SIZED)],
)
def test_b2_the_memory_rule_follows_the_formats_of_the_host(
    monkeypatch: pytest.MonkeyPatch, host: str, kind: MemoryKind
) -> None:
    monkeypatch.setattr(runnable, "session_host", lambda: _host(host))
    assert LEMONADE.memory_kind is kind
    assert LEMONADE.pin_record()["memory"]["rule"] == "fixed_reserve"


def test_the_start_up_prune_keeps_the_role_folders(tmp_path: Path) -> None:
    cfg.models_dir = tmp_path / "models"
    downloaded = lemonade.role_dir(WorkerRole.CHAT, 0) / "cache" / "llama-server"
    downloaded.parent.mkdir(parents=True)
    downloaded.write_bytes(b"x")
    assert engine_store.prune_engines(cfg.models_dir) == []
    assert downloaded.exists()


def test_s7_the_command_starts_lemond_with_its_own_data_folders() -> None:
    argv = _launch()
    root = lemonade.role_dir(WorkerRole.CHAT, 0)
    assert argv == [
        str(BINARY),
        "--port",
        PORT_SLOT,
        "--host",
        "127.0.0.1",
        "--no-broadcast",
        str(root / "cache"),
        str(root / "config"),
    ]


@pytest.mark.parametrize("role", list(MODES))
def test_r1_each_role_registers_one_model_on_the_npu_recipe(role: WorkerRole) -> None:
    _launch(role)
    root = lemonade.role_dir(role, 0)
    assert (root / "cache").is_dir()
    registered = _config_file(role, "user_models.json")
    entry = registered[f"lilbee-{role.value}"]
    assert entry["recipe"] == "flm"
    assert entry["checkpoint"] == TAGS[role]
    assert entry.get("labels") == (["embeddings"] if role is WorkerRole.EMBED else None)
    assert _config_file(role, "recipe_options.json") == {
        f"user.lilbee-{role.value}": {"ctx_size": 2048}
    }


@pytest.mark.parametrize("role", list(MODES))
def test_r1_the_config_names_no_model_folder_and_no_llama_backend(role: WorkerRole) -> None:
    _launch(role)
    assert _config_file(role, "config.json") == {
        "websocket_port": "auto",
        "llamacpp": {"prefer_system": False},
    }


def test_r1_the_context_scales_with_the_slots() -> None:
    _launch(slots=3)
    options = _config_file(WorkerRole.CHAT, "recipe_options.json")
    assert options["user.lilbee-chat"] == {"ctx_size": 6144}


def test_r2_a_second_call_changes_nothing() -> None:
    first = _launch()
    root = lemonade.role_dir(WorkerRole.CHAT, 0)
    files = sorted((root / "config").iterdir())
    before = [f.read_bytes() for f in files]
    assert _launch() == first
    assert sorted((root / "config").iterdir()) == files
    assert [f.read_bytes() for f in files] == before


def test_r2_a_new_ticket_changes_the_registered_tag() -> None:
    _launch()
    ticket = xdna.write_ticket(cfg.models_dir, "llama3.2:1b", ModelTask.CHAT)
    _launch(model=ticket)
    entry = _config_file(WorkerRole.CHAT, "user_models.json")["lilbee-chat"]
    assert entry["checkpoint"] == "llama3.2:1b"


def test_r2_a_model_path_that_is_not_a_ticket_is_refused(tmp_path: Path) -> None:
    weights = tmp_path / "m.bin"
    weights.write_bytes(b"not a model")
    with pytest.raises(ValueError, match="no NPU model tag"):
        _launch(model=weights)


def test_a_gguf_file_with_no_suffix_is_registered_as_a_file(tmp_path: Path) -> None:
    """The registry stores blobs with no suffix, so the content names the format."""
    blob = tmp_path / "0f3a9c"
    blob.write_bytes(b"GGUF")
    _launch(model=blob)
    entry = _config_file(WorkerRole.CHAT, "user_models.json")["lilbee-chat"]
    assert entry == {"checkpoint": str(blob), "recipe": "llamacpp", "source": "local_path"}


def test_a_gguf_header_that_cannot_be_read_answers_as_llama_cpp_does(tmp_path: Path) -> None:
    cut_off = tmp_path / "cut.gguf"
    cut_off.write_bytes(b"GGUF")
    assert LEMONADE.model_meta(cut_off) == LLAMA.model_meta(cut_off)


def test_a_cpu_decode_gguf_load_is_sized_as_llama_cpp_sizes_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A CPU decode takes llama.cpp's own CPU estimate, not the plain GGUF one."""
    model = tmp_path / "m.gguf"
    model.write_bytes(b"GGUF")
    asked: list[MemoryRequest] = []
    monkeypatch.setattr(model_memory, "estimate_gguf_cpu_decode", asked.append)
    request = MemoryRequest(
        model_path=model,
        ctx=2048,
        slots=1,
        gpu_layers=0,
        flash_attn=False,
        kv_cache_type=KvCacheType.F16,
        on_cpu=True,
    )
    LEMONADE.estimate_memory(request)
    assert asked == [request]


@pytest.mark.parametrize(
    ("batch", "args"), [(2048, "--batch-size 2048 --ubatch-size 2048"), (None, None)]
)
def test_a_gguf_launch_passes_the_planned_batch_size(
    tmp_path: Path, batch: int | None, args: str | None
) -> None:
    model = tmp_path / "embed.gguf"
    model.write_bytes(b"GGUF")
    request = replace(_request(model), batch_size=batch)
    LEMONADE.launch_argv(LEMONADE.role_spec(WorkerRole.EMBED, None, None), request)
    options = _config_file(WorkerRole.EMBED, "recipe_options.json")["user.lilbee-embed"]
    assert options.get("llamacpp_args") == args


def test_an_npu_ticket_takes_no_llama_server_batch_size() -> None:
    ticket = xdna.write_ticket(cfg.models_dir, TAGS[WorkerRole.EMBED], ModelTask.EMBEDDING)
    request = replace(_request(ticket), batch_size=2048, flash_attn="on", cache_type="q8_0")
    LEMONADE.launch_argv(LEMONADE.role_spec(WorkerRole.EMBED, None, None), request)
    options = _config_file(WorkerRole.EMBED, "recipe_options.json")["user.lilbee-embed"]
    assert options == {"ctx_size": 2048}


def test_a_gguf_launch_names_the_planned_cache_to_llama_server(tmp_path: Path) -> None:
    model = tmp_path / "chat.gguf"
    model.write_bytes(b"GGUF")
    request = replace(_request(model), flash_attn="on", cache_type="q8_0")
    LEMONADE.launch_argv(LEMONADE.role_spec(WorkerRole.CHAT, None, None), request)
    options = _config_file(WorkerRole.CHAT, "recipe_options.json")["user.lilbee-chat"]
    assert options["llamacpp_args"] == "--flash-attn on --cache-type-k q8_0 --cache-type-v q8_0"


@pytest.mark.usefixtures("_chat_target_8192")
@pytest.mark.parametrize(("free", "window"), [(2 * GIB, 2048), (64 * GIB, 8192)])
def test_a_gguf_chat_window_shrinks_to_fit_memory(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, free: int, window: int
) -> None:
    """Each token of the window costs 1 MiB here, so 2 GiB cannot hold the target."""
    monkeypatch.setattr(runnable, "session_host", lambda: _host("no-accel-linux"))
    monkeypatch.setattr(lemonade, "estimate_gguf_memory", _a_mebibyte_a_token)
    model = tmp_path / "chat.gguf"
    model.write_bytes(b"GGUF")
    meta = {"context_length": "32768"}
    planned = resolve_chat_ctx(model, meta, engine=LEMONADE, available_bytes=free)
    assert planned == window


def test_a_linux_arm_host_offers_only_xdna_models(monkeypatch: pytest.MonkeyPatch) -> None:
    arm = host_caps.collect(
        system="Linux", machine="aarch64", cpu_info={}, nvidia=None, accel_devices=[]
    )
    monkeypatch.setattr(runnable, "session_host", lambda: arm)
    assert LEMONADE.formats == {ModelFormat.XDNA}


def test_r3_the_swap_entry_names_the_model_and_checks_live() -> None:
    for role in MODES:
        launch = InstanceLaunch(
            role=role, argv=_launch(role), env_overrides={}, model="m", replica=0
        )
        extras = LEMONADE.swap_extras(launch)
        assert extras == {"checkEndpoint": "/live", "useModelName": f"user.lilbee-{role.value}"}
        launch = replace(launch, swap_extras=extras)
        config = json.loads(build_swap_config([launch], {launch.model_id: 5800}, engine_logs={}))
        entry = config["models"][launch.model_id]
        assert entry["useModelName"] == f"user.lilbee-{role.value}"
        assert entry["checkEndpoint"] == "/live"


def test_r4_held_lemonade_ports_do_not_refuse_the_launch() -> None:
    held: list[socket.socket] = []
    try:
        for port in (8001, 9000):
            server = socket.socket()
            try:
                server.bind(("127.0.0.1", port))
            except OSError:
                server.close()
                continue
            server.listen()
            held.append(server)
        assert _launch()[0] == str(BINARY)
    finally:
        for server in held:
            server.close()


def test_r4_the_fixed_port_helpers_are_gone() -> None:
    for name in ("CHILD_PORTS", "WEBSOCKET_PORT", "busy_ports", "port_is_busy"):
        assert not hasattr(lemonade, name)


def test_r6_every_role_and_replica_has_its_own_folder() -> None:
    folders = {lemonade.role_dir(role, r) for role in MODES for r in (0, 1)}
    assert len(folders) == 4
    _launch(WorkerRole.CHAT, replica=0)
    _launch(WorkerRole.CHAT, replica=1)
    assert (lemonade.role_dir(WorkerRole.CHAT, 0) / "config" / "user_models.json").is_file()
    assert (lemonade.role_dir(WorkerRole.CHAT, 1) / "config" / "user_models.json").is_file()


def test_the_adapter_names_no_model_folder_and_no_llama_server() -> None:
    for name in ("resolve_llama_server", "_place_model", "_links_to"):
        assert not hasattr(lemonade, name)


def test_s14_a_role_the_server_does_not_answer_is_refused() -> None:
    for role in (WorkerRole.VISION,):
        with pytest.raises(ProviderError):
            LEMONADE.role_spec(role, None, None)


def test_s9_a_store_never_takes_lemonade_vectors_by_default() -> None:
    assert not proof.is_proven("lemonade")
    assert proof.experimental_devices("lemonade") == ("AMD XDNA2 NPU",)


def test_the_adapter_ships_in_the_choice_table() -> None:
    assert choice.ADAPTERS[EngineName.LEMONADE] is LEMONADE


INSTALL_GUIDE = "https://lemonade-server.ai/docs/guide/install/"
EMBEDDABLE = f"https://github.com/lemonade-sdk/lemonade/releases/tag/v{lemonade._VERSION}"
USER_LEMOND = Path("/opt/lemonade/lemond")


def _no_store_build(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(choice, "store_tool", lambda *_a: None)


def test_g3_a_lemond_on_path_is_the_binary_when_the_store_has_none(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The upstream embeddable README names the ``lemond`` executable (``lemond.exe`` on
    Windows) as the Lemonade instance:
    https://github.com/lemonade-sdk/lemonade/blob/v2026.44.1/docs/embeddable/README.md
    """
    _no_store_build(monkeypatch)
    monkeypatch.setattr(lemonade.shutil, "which", lambda name: str(USER_LEMOND))
    assert LEMONADE.binary() == USER_LEMOND


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX execute bit")
def test_g3_a_lemond_file_that_is_not_executable_is_not_installed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A real mode-644 ``lemond`` on PATH is no binary; ``shutil.which`` is not mocked."""
    _no_store_build(monkeypatch)
    fake = tmp_path / "lemond"
    fake.write_text("#!/bin/sh\n", encoding="utf-8")
    fake.chmod(0o644)
    monkeypatch.setenv("PATH", str(tmp_path))
    assert LEMONADE.user_binary() is None
    assert EngineName.LEMONADE not in choice.installed_engines()
    fake.chmod(0o755)
    assert LEMONADE.user_binary() == fake


def test_g3_a_store_build_wins_over_the_one_on_path(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(choice, "store_tool", lambda *_a: BINARY)
    monkeypatch.setattr(lemonade.shutil, "which", lambda name: str(USER_LEMOND))
    assert LEMONADE.binary() == BINARY


def test_g3_the_lookup_asks_for_lemond(monkeypatch: pytest.MonkeyPatch) -> None:
    asked: list[str] = []
    monkeypatch.setattr(lemonade.shutil, "which", lambda name: asked.append(name))
    assert LEMONADE.user_binary() is None
    assert asked == ["lemond"]


def test_g3_a_missing_install_says_where_to_get_lemonade(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _no_store_build(monkeypatch)
    monkeypatch.setattr(lemonade.shutil, "which", lambda name: None)
    with pytest.raises(ProviderError) as exc:
        LEMONADE.binary()
    text = str(exc.value)
    assert INSTALL_GUIDE in text
    assert EMBEDDABLE in text
    assert "PATH" in text
    assert "lilbee engine install" not in text


def test_g3_the_store_lookup_asks_for_lemond_of_the_pin_on_the_session_host(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    asked: list[tuple[object, ...]] = []

    def _record(*args: object) -> Path:
        asked.append(args)
        return BINARY

    monkeypatch.setattr(choice, "store_tool", _record)
    assert LEMONADE.binary() == BINARY
    [(pin, tool, host)] = asked
    assert pin == LEMONADE.pin_record()
    assert tool == "lemond"
    assert host == runnable.session_host()


def test_g3_the_pin_record_follows_an_installed_published_build(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg.models_dir = tmp_path / "models"
    file = "lilbee_engine_lemonade-2099.1.0-1.npu-py3-none-manylinux_2_38_x86_64.whl"
    digest = "ab" * 32
    row = {"file": file, "url": f"https://example.com/packs/{file}", "sha256": digest, "size": 1}
    folder = engine_store.engines_root(cfg.models_dir)
    (folder / "lemonade" / "2099.1.0-npu").mkdir(parents=True)
    (folder / engine_index.CACHE_NAME).write_text(json.dumps([row]), encoding="utf-8")
    engine_index.PUBLISHED.reset()
    monkeypatch.setattr(runnable, "session_host", lambda: _host("amd-xdna2-linux"))
    record = LEMONADE.pin_record()
    assert record["version"] == "2099.1.0"
    assert record["sha256"] == digest


_NEEDS_THE_PACK_LIBRARIES = b"""#!/bin/sh
case "$LD_LIBRARY_PATH" in */lilbee_engine_lemonade/lib*) exit 0 ;; esac
exit 127
"""


def _pack(build: int) -> bytes:
    out = io.BytesIO()
    metadata = (
        f"Metadata-Version: 2.4\nName: lilbee-engine-lemonade\nVersion: {build}\n"
        f"License-Expression: {LEMONADE.pin_record()['licenses'][0]}\n"
    )
    with zipfile.ZipFile(out, "w") as archive:
        for name, data in (
            ("lilbee_engine_lemonade/bin/lemond", _NEEDS_THE_PACK_LIBRARIES),
            ("lilbee_engine_lemonade/lib/libdrm_amdgpu.so.1", f"build {build}".encode()),
            ("lilbee_engine_lemonade-1.dist-info/METADATA", metadata.encode()),
        ):
            info = zipfile.ZipInfo(name)
            info.external_attr = 0o100755 << 16
            archive.writestr(info, data)
    return out.getvalue()


def _pack_row(version: str, data: bytes) -> dict[str, object]:
    file = f"lilbee_engine_lemonade-{version}-1.npu-py3-none-manylinux_2_38_x86_64.whl"
    return {
        "file": file,
        "url": f"https://github.com/tobocop2/lilbee-engine-packs/releases/download/t/{file}",
        "sha256": hashlib.sha256(data).hexdigest(),
        "size": len(data),
    }


@pytest.mark.skipif(sys.platform == "win32", reason="the server is a shell script")
def test_g3_an_update_starts_and_resolves_the_new_build(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    host = _host("amd-xdna2-linux")
    old, new = _pack(1), _pack(2)
    rows = [_pack_row("2026.44.1", old), _pack_row("2099.1.0", new)]
    folder = engine_store.engines_root(cfg.models_dir)
    folder.mkdir(parents=True)
    (folder / engine_index.CACHE_NAME).write_text(json.dumps(rows), encoding="utf-8")
    engine_index.PUBLISHED.reset()
    monkeypatch.setattr(cfg, "engine_index_url", "https://index.test/engine_packs.json")
    monkeypatch.setattr(engine_service, "refresh_session_host", lambda: host)
    monkeypatch.setattr(engine_manifest, "host_os_version", lambda host_os: "2.39")

    def _download(url: str, dest: Path, size: int, **kwargs: object) -> Path:
        dest.mkdir(parents=True, exist_ok=True)
        target = dest / url.rsplit("/", 1)[1]
        target.write_bytes(new)
        return target

    monkeypatch.setattr(engine_store, "download_url", _download)
    first = tmp_path / str(rows[0]["file"])
    first.write_bytes(old)
    record = LEMONADE.pin_record()
    lock = engine_store.PinLock(
        "lemonade",
        "2026.44.1",
        "npu",
        {},
        tuple(record["licenses"]),
        str(rows[0]["sha256"]),
        "lemond",
    )
    engine_store.EngineStore(folder).install_from_wheel(lock, first)

    changed = engine_service.update("lemonade")

    assert [u.new_version for u in changed] == ["2099.1.0"]
    build = folder / "lemonade" / "2099.1.0-npu"
    assert LEMONADE.binary().is_relative_to(build)
    assert LEMONADE.pin_record()["platforms"]["linux-x86_64-npu"]["sha256"] == rows[1]["sha256"]


def test_g3_a_missing_install_with_a_pack_gives_the_install_command(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _no_store_build(monkeypatch)
    monkeypatch.setattr(lemonade.shutil, "which", lambda name: None)
    monkeypatch.setattr(lemonade, "pack_digest", lambda *_a: "ab" * 32)
    advised: list[tuple[object, object]] = []

    def _advice(adapter: object, host: object) -> str:
        advised.append((adapter, host))
        return "Run lilbee engine install lemonade."

    monkeypatch.setattr(choice, "install_advice", _advice)
    with pytest.raises(ProviderError) as exc:
        LEMONADE.binary()
    assert str(exc.value) == (
        "The Lemonade engine is not installed. Run lilbee engine install lemonade."
    )
    assert advised == [(LEMONADE, runnable.session_host())]


def test_g3_a_missing_install_is_not_found_for_the_callers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _no_store_build(monkeypatch)
    monkeypatch.setattr(lemonade.shutil, "which", lambda name: None)
    with pytest.raises(ProviderError) as exc:
        LEMONADE.binary()
    assert exc.value.kind is ProviderErrorKind.NOT_FOUND


def test_g3_the_hint_sends_a_windows_user_to_the_archive() -> None:
    """Stand-in for the upstream Windows installer, which installs no ``lemond.exe``.

    The MSI installs ``LemonadeServer.exe``, a tray app that embeds the server
    (src/cpp/installer/Product.wxs.in, lines 155-161, at v2026.44.1). Only the
    lemonade-embeddable zip holds ``lemond.exe`` (docs/embeddable/README.md, lines 26-35).
    """
    hint = LEMONADE.install_hint
    assert "the Windows installer has no lemond" in hint
    assert hint.index("lemonade-embeddable") < hint.index(INSTALL_GUIDE)
    assert "On Linux" in hint


def test_g3_a_lemond_on_path_counts_as_installed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(lemonade.shutil, "which", lambda name: str(USER_LEMOND))
    assert EngineName.LEMONADE in choice.installed_engines()
    monkeypatch.setattr(lemonade.shutil, "which", lambda name: None)
    assert EngineName.LEMONADE not in choice.installed_engines()


def test_g3_install_refuses_with_the_user_install_steps(monkeypatch: pytest.MonkeyPatch) -> None:
    """No Lemonade pack is published, so ``engine install`` points at the upstream install."""
    monkeypatch.setattr(engine_service, "refresh_session_host", lambda: _host("amd-xdna2-linux"))
    with pytest.raises(engine_service.EngineRefusedError) as exc:
        engine_service.install("lemonade")
    text = str(exc.value)
    assert "No pack of lemonade is published yet." in text
    assert INSTALL_GUIDE in text


def test_b3_vision_is_refused_until_a_run_records_an_npu_image_reply() -> None:
    with pytest.raises(ProviderError, match="does not serve"):
        LEMONADE.role_spec(WorkerRole.VISION, None, None)


def _planned_launch(ticket: Path) -> dict[str, object]:
    """The ``recipe_options.json`` of a one-slot chat launch at the context lilbee plans."""
    ctx = resolve_chat_ctx(ticket, LEMONADE.model_meta(ticket), engine=LEMONADE)
    LEMONADE.launch_argv(LEMONADE.role_spec(WorkerRole.CHAT, None, None), _request(ticket, ctx=ctx))
    return _config_file(WorkerRole.CHAT, "recipe_options.json")


@pytest.fixture
def _chat_target_8192(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cfg, "chat_n_ctx_target", 8192)
    monkeypatch.setattr(cfg, "num_ctx_max", None)


@pytest.mark.usefixtures("_chat_target_8192")
def test_c2_a_chat_launch_caps_ctx_size_at_the_published_window() -> None:
    row = {m.hf_repo: m for m in parse_models(PINNED)}["gemma4e-flash:e2b"]
    ticket = download_model(row, None)
    assert _planned_launch(ticket) == {"user.lilbee-chat": {"ctx_size": 1024}}


@pytest.mark.usefixtures("_chat_target_8192")
def test_c2_a_ticket_without_a_context_length_keeps_the_default_bound() -> None:
    ticket = xdna.write_ticket(cfg.models_dir, "gemma4e-flash:e2b", ModelTask.CHAT, 6.0)
    assert LEMONADE.model_meta(ticket) is None
    assert _planned_launch(ticket) == {"user.lilbee-chat": {"ctx_size": 8192}}


def _reply(name: str) -> object:
    """A Lemonade reply from tests/fixtures/lemonade; sources.txt says where each came from."""
    return json.loads((LEMONADE_REPLIES / name).read_text(encoding="utf-8"))


# The fix names no command: lilbee's lemond runs on a port of its own, and only while
# llama-swap has the model loaded, so no Lemonade CLI command reaches it.
NPU_FIX = "Check that the AMD XDNA driver is installed, then restart lilbee."


def test_d1_the_parser_reads_a_model_lemond_lists_on_the_cpu_as_a_refusal() -> None:
    refusal = lemonade.npu_refusal(_reply("health-cpu-v2026.44.1.json"), "Qwen3-0.6B-GGUF")
    assert refusal == f"Lemonade loaded Qwen3-0.6B-GGUF on the CPU, not the NPU. {NPU_FIX}"


def test_d1_a_model_lemond_lists_on_the_npu_confirms_the_claim() -> None:
    health = _reply("health-docs-v2026.44.1.json")
    assert lemonade.npu_refusal(health, "Llama-3.2-1B-Instruct-Hybrid") is None


@pytest.mark.parametrize(
    "reply", ["health-docs-v2026.44.1.json", "health-after-refused-load-v2026.44.1.json"]
)
def test_d1_a_model_absent_from_the_reply_is_not_confirmed(reply: str) -> None:
    refusal = lemonade.npu_refusal(_reply(reply), lemonade.model_name(WorkerRole.CHAT))
    assert refusal == (
        "Lemonade does not list user.lilbee-chat as loaded, so it cannot confirm the NPU. "
        f"{NPU_FIX}"
    )


@pytest.mark.parametrize("reply", [None, [], {"all_models_loaded": "x"}, {}])
def test_d1_a_reply_with_no_model_list_is_not_confirmed(reply: object) -> None:
    assert lemonade.npu_refusal(reply, "user.lilbee-chat") is not None


def test_d1_a_listed_model_with_no_device_text_is_not_confirmed() -> None:
    reply = {"all_models_loaded": ["x", {"model_name": "user.lilbee-chat", "device": None}]}
    assert lemonade.npu_refusal(reply, "user.lilbee-chat") == (
        f"Lemonade loaded user.lilbee-chat on another device, not the NPU. {NPU_FIX}"
    )


@pytest.mark.parametrize("role", [WorkerRole.CHAT, WorkerRole.EMBED])
def test_d1_each_role_checks_its_own_model_on_the_health_route(role: WorkerRole) -> None:
    check = LEMONADE.request_profile(role).device_check
    assert check is not None
    assert check.path == "/v1/health"
    listed = {"all_models_loaded": [{"model_name": lemonade.model_name(role), "device": "npu"}]}
    assert check.refusal(listed) is None


def test_e2_an_unsupported_flm_backend_gives_the_no_npu_error() -> None:
    check = LEMONADE.request_profile(WorkerRole.CHAT).load_failure_check
    assert check is not None
    assert check.path == "/v1/system-info"
    assert check.refusal(_reply("system-info-no-npu-v2026.44.1.json")) == (
        "This machine has no NPU that Lemonade can use: Requires AMD XDNA 2 AMD NPU. "
        "Choose a CPU or GPU engine for this role."
    )


@pytest.mark.parametrize(
    "info",
    [
        None,
        {},
        {"recipes": {"flm": {"backends": {"npu": "x"}}}},
        {"recipes": {"flm": {"backends": {"npu": ["unsupported"]}}}},
        {"recipes": {"flm": {"backends": {"npu": {"state": "installed"}}}}},
    ],
)
def test_e2_a_reply_that_does_not_say_unsupported_gives_no_reason(info: object) -> None:
    assert lemonade.no_npu_refusal(info) is None


def test_e2_an_unsupported_backend_without_a_message_gives_the_sentence_alone() -> None:
    info = {"recipes": {"flm": {"backends": {"npu": {"state": "unsupported"}}}}}
    assert lemonade.no_npu_refusal(info) == (
        "This machine has no NPU that Lemonade can use. Choose a CPU or GPU engine for this role."
    )
