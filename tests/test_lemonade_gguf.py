"""GGUF models through Lemonade on a host with no XDNA2 NPU."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import gguf
import pytest

from lilbee.app import engine_service
from lilbee.catalog import runnable, xdna
from lilbee.catalog.types import ModelFormat, ModelTask
from lilbee.core.config import cfg
from lilbee.providers.fleet import host_caps, model_memory
from lilbee.providers.fleet.engines import choice, lemonade
from lilbee.providers.fleet.engines.base import EngineName, LaunchRequest
from lilbee.providers.fleet.engines.lemonade import LEMONADE
from lilbee.providers.fleet.host_caps import HostCaps
from lilbee.providers.fleet.memory_types import (
    KvCacheType,
    MemoryEstimate,
    MemoryKind,
    MemoryRequest,
)
from lilbee.providers.roles import RoleTarget, WorkerRole

CHAT_REF = "Qwen/Qwen3-0.6B-GGUF/Qwen3-0.6B-Q4_K_M.gguf"
EMBED_REF = "nomic-ai/nomic-embed-text-v1.5-GGUF/nomic-embed-text-v1.5.Q4_K_M.gguf"
CONTEXT = 4096


def _collect(system: str, machine: str, accel: list[tuple[str, str]] | None) -> HostCaps:
    return host_caps.collect(
        system=system, machine=machine, cpu_info={}, nvidia=None, accel_devices=accel
    )


NO_NPU = _collect("Linux", "x86_64", [])
OLDER_XDNA = _collect("Linux", "x86_64", [("0x1022", "0x1502")])
XDNA2 = _collect("Linux", "x86_64", [("0x1022", "0x17f0")])
UNREAD_WINDOWS = _collect("Windows", "AMD64", None)
MACOS = _collect("Darwin", "arm64", None)


def _on(monkeypatch: pytest.MonkeyPatch, host: HostCaps) -> None:
    monkeypatch.setattr(runnable, "session_host", lambda: host)


@pytest.fixture(autouse=True)
def _isolated(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A private data folder and a ``lemond``, so the engine reads as installed."""
    monkeypatch.setattr(cfg, "models_dir", tmp_path / "models")
    monkeypatch.setattr(cfg, "data_root", tmp_path / "data")
    monkeypatch.setattr(cfg, "engine_choices", None)
    monkeypatch.setattr(cfg, "preferred_engine", "auto")
    lemond = tmp_path / "bin" / "lemond"
    monkeypatch.setattr(type(LEMONADE), "user_binary", lambda _: lemond)
    _on(monkeypatch, NO_NPU)


def _gguf(path: Path) -> Path:
    writer = gguf.GGUFWriter(str(path), "llama")
    writer.add_context_length(CONTEXT)
    writer.add_block_count(1)
    writer.add_embedding_length(16)
    writer.add_head_count(2)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return path


def _choose(ref: str, role: WorkerRole, preferred: str = "auto", override: str | None = None):
    return choice.choose_engine(
        fmt=ModelFormat.GGUF,
        host=runnable.session_host,
        installed=choice.installed_engines(),
        preferred=preferred,
        override=override,
        role=role,
        model=ref,
    )


def _offered(ref: str) -> list[str]:
    return [option.name for option in engine_service.engine_options(ref)]


def _launch(
    model: Path,
    role: WorkerRole = WorkerRole.CHAT,
    target: RoleTarget = RoleTarget.GPU,
    mmproj: Path | None = None,
) -> Callable[[str], dict]:
    request = LaunchRequest(
        binary=Path("/engines/bin/lemond"),
        model_path=model,
        devices=(),
        n_gpu_layers=0,
        slots=1,
        ctx_per_slot=2048,
        target=target,
        mmproj=mmproj,
    )
    LEMONADE.launch_argv(LEMONADE.role_spec(role, None, None), request)

    def read(name: str) -> dict:
        path = lemonade.role_dir(role, 0) / "config" / name
        return json.loads(path.read_text(encoding="utf-8"))

    return read


# C: the engine choice (TUI picker, REST options route, CLI and MCP read the same service)


@pytest.mark.parametrize("host", [NO_NPU, OLDER_XDNA], ids=["no-npu", "xdna1"])
def test_c1_a_gguf_model_offers_lemonade_on_a_host_with_no_xdna2(
    monkeypatch: pytest.MonkeyPatch, host: HostCaps
) -> None:
    _on(monkeypatch, host)
    assert str(EngineName.LEMONADE) in _offered(CHAT_REF)


def test_c2_the_rest_view_of_a_gguf_model_lists_lemonade() -> None:
    view = engine_service.model_engines(CHAT_REF)
    assert str(EngineName.LEMONADE) in [option.name for option in view.options]
    assert view.auto_now == str(EngineName.LLAMA)


@pytest.mark.parametrize(
    "host", [NO_NPU, OLDER_XDNA, XDNA2, UNREAD_WINDOWS], ids=["no-npu", "xdna1", "xdna2", "unread"]
)
def test_c3_auto_keeps_llama_cpp(monkeypatch: pytest.MonkeyPatch, host: HostCaps) -> None:
    _on(monkeypatch, host)
    for role, ref in ((WorkerRole.CHAT, CHAT_REF), (WorkerRole.EMBED, EMBED_REF)):
        assert _choose(ref, role).name is EngineName.LLAMA


@pytest.mark.parametrize(
    "host", [XDNA2, UNREAD_WINDOWS, MACOS], ids=["xdna2", "unread-windows", "macos"]
)
def test_c4_other_hosts_offer_no_lemonade_for_gguf(
    monkeypatch: pytest.MonkeyPatch, host: HostCaps
) -> None:
    _on(monkeypatch, host)
    assert str(EngineName.LEMONADE) not in _offered(CHAT_REF)
    assert _choose(CHAT_REF, WorkerRole.CHAT, override="lemonade").name is None


@pytest.mark.parametrize(
    ("role", "ref"), [(WorkerRole.CHAT, CHAT_REF), (WorkerRole.EMBED, EMBED_REF)]
)
def test_c5_the_saved_choice_picks_lemonade_without_a_notice(
    role: WorkerRole, ref: str
) -> None:
    picked = _choose(ref, role, override="lemonade")
    assert (picked.name, picked.notice) == (EngineName.LEMONADE, None)


def test_c6_the_preference_moves_chat_and_embed_and_leaves_rerank() -> None:
    assert _choose(CHAT_REF, WorkerRole.CHAT, preferred="lemonade").name is EngineName.LEMONADE
    assert _choose(EMBED_REF, WorkerRole.EMBED, preferred="lemonade").name is EngineName.LEMONADE
    assert _choose(CHAT_REF, WorkerRole.RERANK, preferred="lemonade").name is EngineName.LLAMA


def test_c7_engine_use_saves_lemonade_for_a_gguf_model() -> None:
    assert engine_service.use(CHAT_REF, "lemonade") == "lemonade"
    assert engine_service.saved_engine(CHAT_REF) == "lemonade"


def test_c8_xdna_models_still_have_lemonade_as_their_only_engine() -> None:
    assert choice.serving_engines(ModelFormat.XDNA, WorkerRole.CHAT) == [EngineName.LEMONADE]


# L: the launch of a GGUF model


def test_l1_a_chat_launch_registers_the_downloaded_file(tmp_path: Path) -> None:
    model = _gguf(tmp_path / "chat.gguf")
    entry = _launch(model)("user_models.json")["lilbee-chat"]
    assert entry == {"checkpoint": str(model), "recipe": "llamacpp", "source": "local_path"}


def test_l2_an_embed_launch_labels_the_file_as_embeddings(tmp_path: Path) -> None:
    model = _gguf(tmp_path / "embed.gguf")
    entry = _launch(model, WorkerRole.EMBED)("user_models.json")["lilbee-embed"]
    assert (entry["source"], entry["labels"]) == ("local_path", ["embeddings"])


def test_l3_a_vision_chat_model_keeps_its_projector(tmp_path: Path) -> None:
    model = _gguf(tmp_path / "chat.gguf")
    projector = _gguf(tmp_path / "mmproj.gguf")
    entry = _launch(model, mmproj=projector)("user_models.json")["lilbee-chat"]
    assert entry["checkpoints"] == {"main": str(model), "mmproj": str(projector)}


@pytest.mark.parametrize(
    ("target", "backend"), [(RoleTarget.GPU, None), (RoleTarget.CPU, "cpu")], ids=["gpu", "cpu"]
)
def test_l4_only_a_cpu_target_names_a_backend(
    tmp_path: Path, target: RoleTarget, backend: str | None
) -> None:
    options = _launch(_gguf(tmp_path / "m.gguf"), target=target)("recipe_options.json")
    assert options["user.lilbee-chat"].get("llamacpp_backend") == backend


def test_l5_the_private_lemond_ignores_a_llama_server_on_path(tmp_path: Path) -> None:
    config = _launch(_gguf(tmp_path / "m.gguf"))("config.json")
    assert config["llamacpp"]["prefer_system"] is False


def test_l6_the_window_comes_from_the_gguf_header(
    tmp_path: Path, real_gguf_parser: Path
) -> None:
    meta = LEMONADE.model_meta(_gguf(tmp_path / "m.gguf"))
    assert meta is not None and meta["context_length"] == str(CONTEXT)


def test_l7_the_memory_charge_is_the_gguf_estimate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The real GGUF estimator needs the parser of the llama.cpp pack, so a marker stands in."""
    marker = MemoryEstimate(kind=MemoryKind.SIZED, device_bytes=7, host_bytes=3, shared_bytes=5)
    monkeypatch.setitem(model_memory.FORMAT_ESTIMATORS, ModelFormat.GGUF, lambda _: marker)
    request = MemoryRequest(
        model_path=_gguf(tmp_path / "m.gguf"),
        ctx=2048,
        slots=1,
        gpu_layers=999,
        flash_attn=False,
        kv_cache_type=KvCacheType.F16,
    )
    assert LEMONADE.estimate_memory(request) == marker


def test_l8_an_xdna_ticket_on_an_xdna2_host_keeps_the_npu_recipe(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _on(monkeypatch, XDNA2)
    ticket = xdna.write_ticket(cfg.models_dir, "qwen3:0.6b", ModelTask.CHAT)
    entry = _launch(ticket)("user_models.json")["lilbee-chat"]
    assert entry == {"checkpoint": "qwen3:0.6b", "recipe": "flm"}
