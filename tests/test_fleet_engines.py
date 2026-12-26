"""The llama.cpp engine adapter: each duty answers the way the code behind it does."""

from __future__ import annotations

import os
import random
import re
from pathlib import Path
from typing import Any

import pytest

from lilbee._generated.engine_archs import ENGINE_LLAMA_CPP_REF
from lilbee.catalog.compat import lists
from lilbee.catalog.runnable import session_host
from lilbee.catalog.types import DeclaredArch, ModelFormat
from lilbee.core.config.enums import KvCacheType
from lilbee.providers.fleet import adapters, cuda_runtime
from lilbee.providers.fleet.engines import LLAMA, EngineName, LaunchRequest
from lilbee.providers.fleet.engines.llama import _PACK_VERSION
from lilbee.providers.fleet.launch import InstanceLaunch
from lilbee.providers.fleet.memory_types import MemoryEstimate, MemoryKind, MemoryRequest
from lilbee.providers.fleet.vram import GgufVramEstimate
from lilbee.providers.roles import RerankMode, WorkerRole
from tests._gguf_fixture import make_minimal_gguf

_LLAMA_MODULE = "lilbee.providers.fleet.engines.llama"
_MEMORY_MODULE = "lilbee.providers.fleet.model_memory"
_SWEEP_INPUTS = 400


def test_llama_identity_fields() -> None:
    assert LLAMA.name is EngineName.LLAMA
    assert LLAMA.formats == {ModelFormat.GGUF}


def test_llama_supports_known_and_rejects_unknown_architecture() -> None:
    known = LLAMA.arch_set(ModelFormat.GGUF, None, session_host())
    assert known is not None and known.names
    assert lists(LLAMA, DeclaredArch(gguf=sorted(known.names)[0]), None, session_host())
    assert not lists(LLAMA, DeclaredArch(gguf="no-such-architecture"), None, session_host())


def test_llama_serves_every_role() -> None:
    assert LLAMA.served_roles == set(WorkerRole)


def test_llama_binary_resolves_through_the_bundled_tool(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(f"{_LLAMA_MODULE}.resolve_llama_server", lambda: Path("/bin/srv"))
    assert LLAMA.binary() == Path("/bin/srv")


def test_llama_identity_digests_the_binary(tmp_path: Path) -> None:
    binary = tmp_path / "srv"
    binary.write_bytes(b"engine")
    assert re.fullmatch(rf"{re.escape(str(binary))}@[0-9a-f]{{64}}", LLAMA.identity(binary))
    assert LLAMA.identity(tmp_path / "missing").endswith("@unreadable")


def test_llama_pin_record_version_is_the_version_of_the_pack() -> None:
    record = LLAMA.pin_record()
    assert record["version"] == LLAMA.pack_pin()["version"] == _PACK_VERSION
    assert record["upstream_ref"] == LLAMA.pack_pin()["upstream_ref"] == ENGINE_LLAMA_CPP_REF
    assert record["upstream_ref"] != record["version"]
    assert set(record) == {
        "engine",
        "version",
        "upstream_ref",
        "backend",
        "tool",
        "libraries",
        "launch",
        "platforms",
        "memory",
        "licenses",
    }
    assert record["libraries"] == ["ggml-base"]
    assert record["memory"] == {"sizing": ["gguf-parser", "--model", "{model}"], "rule": None}


def test_llama_role_spec_picks_rerank_embed_or_default() -> None:
    llm = LLAMA.role_spec(WorkerRole.RERANK, RerankMode.LLM, None)
    assert llm is adapters.LLM_RERANK_SPEC
    assert LLAMA.role_spec(WorkerRole.RERANK, None, None) is adapters.ROLE_SPECS[WorkerRole.RERANK]
    decoder = LLAMA.role_spec(WorkerRole.EMBED, None, {"architecture": "qwen3"})
    assert decoder.extra_args == ("--embeddings", "--pooling", "last")
    assert LLAMA.role_spec(WorkerRole.CHAT, None, None) is adapters.ROLE_SPECS[WorkerRole.CHAT]


def test_llama_role_spec_ignores_a_rerank_mode_on_other_roles() -> None:
    spec = LLAMA.role_spec(WorkerRole.CHAT, RerankMode.LLM, None)
    assert spec is adapters.ROLE_SPECS[WorkerRole.CHAT]


def test_llama_launch_argv_refuses_a_reranker_on_a_build_without_pooling(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from lilbee.providers.base import ProviderError

    binary = tmp_path / "srv"
    monkeypatch.setattr(adapters, "engine_help", lambda _binary: "  --model X  text\n")
    request = LaunchRequest(
        binary=binary,
        model_path=Path("/m/r.gguf"),
        devices=(0,),
        n_gpu_layers=-1,
        slots=1,
        ctx_per_slot=512,
    )
    with pytest.raises(ProviderError, match=r"srv does not list --pooling"):
        LLAMA.launch_argv(adapters.ROLE_SPECS[WorkerRole.RERANK], request)
    embed = LLAMA.launch_argv(adapters.ROLE_SPECS[WorkerRole.EMBED], request)
    assert "--embeddings" in embed


def test_llama_launch_argv_matches_the_argv_builder(tmp_path: Path) -> None:
    binary = tmp_path / "srv"
    binary.write_text("#!/bin/sh\necho '  --model X  text'\n", encoding="utf-8")
    binary.chmod(0o755)
    spec = adapters.ROLE_SPECS[WorkerRole.CHAT]
    request = LaunchRequest(
        binary=binary,
        model_path=Path("/m/a.gguf"),
        devices=(0, 1),
        device_names=("CUDA0", "CUDA1"),
        n_gpu_layers=-1,
        slots=2,
        ctx_per_slot=4096,
        tensor_split=(1, 1),
        expert_offload=("exps_a", "exps_b"),
        fit_target_mib=(512, 512),
        kv_unified_per_slot=4096,
    )
    assert LLAMA.launch_argv(spec, request) == adapters.build_server_argv(
        binary=binary,
        spec=spec,
        model_path=Path("/m/a.gguf"),
        devices=(0, 1),
        device_names=("CUDA0", "CUDA1"),
        n_gpu_layers=-1,
        slots=2,
        ctx_per_slot=4096,
        tensor_split=(1, 1),
        expert_offload=("exps_a", "exps_b"),
        fit_target_mib=(512, 512),
        kv_unified_per_slot=4096,
    )


def test_llama_discover_devices_probes_the_binary(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[Path] = []

    def probe(binary: Path) -> str:
        seen.append(binary)
        return "probed"

    monkeypatch.setattr(f"{_LLAMA_MODULE}.probe_devices", probe)
    assert LLAMA.discover_devices(Path("/bin/srv")) == "probed"
    assert seen == [Path("/bin/srv")]


def test_llama_estimate_memory_passes_every_request_field(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: dict[str, Any] = {}

    def estimate(model_path: Path, **kwargs: Any) -> GgufVramEstimate:
        seen["model_path"] = model_path
        seen.update(kwargs)
        return GgufVramEstimate(
            vram_bytes=40,
            ram_bytes=5,
            unified_bytes=60,
            per_device_vram=(30, 10),
            per_device_unified=(35, 25),
        )

    monkeypatch.setattr(f"{_MEMORY_MODULE}.estimate_instance_footprint", estimate)
    request = MemoryRequest(
        model_path=Path("/m/a.gguf"),
        ctx=8192,
        slots=2,
        gpu_layers=33,
        flash_attn=True,
        kv_cache_type=KvCacheType.Q8_0,
        mmproj_path=Path("/m/p.gguf"),
        tensor_split=(2, 1),
        batch_size=512,
        ubatch_size=1024,
        expert_offload=("blk.*",),
    )
    assert LLAMA.estimate_memory(request) == MemoryEstimate(
        kind=MemoryKind.SIZED,
        device_bytes=40,
        host_bytes=5,
        shared_bytes=60,
        per_device=(30, 10),
        per_device_shared=(35, 25),
    )
    assert seen == {
        "model_path": Path("/m/a.gguf"),
        "ctx": 8192,
        "slots": 2,
        "gpu_layers": 33,
        "flash_attn": True,
        "kv_cache_type": KvCacheType.Q8_0,
        "mmproj_path": Path("/m/p.gguf"),
        "tensor_split": (2, 1),
        "batch_size": 512,
        "ubatch_size": 1024,
        "expert_offload": ("blk.*",),
    }


def test_llama_memory_estimate_charges_what_the_parser_estimate_charged(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rng = random.Random(1180)
    request = MemoryRequest(
        model_path=Path("/m/a.gguf"),
        ctx=4096,
        slots=1,
        gpu_layers=-1,
        flash_attn=False,
        kv_cache_type=KvCacheType.F16,
    )
    compared = 0
    for _ in range(_SWEEP_INPUTS):
        width = rng.randint(0, 4)
        parsed = GgufVramEstimate(
            vram_bytes=rng.randint(0, 10**11),
            ram_bytes=rng.randint(0, 10**10),
            unified_bytes=rng.randint(0, 10**11),
            per_device_vram=tuple(rng.randint(0, 10**10) for _ in range(width)),
            per_device_unified=tuple(rng.randint(0, 10**10) for _ in range(width)),
        )
        monkeypatch.setattr(
            f"{_MEMORY_MODULE}.estimate_instance_footprint",
            lambda *_a, _parsed=parsed, **_k: _parsed,
        )
        estimate = LLAMA.estimate_memory(request)
        assert estimate.host_bytes == parsed.ram_bytes
        for unified in (False, True):
            assert estimate.footprint(unified=unified) == parsed.footprint(unified=unified)
            compared += 1
    assert compared == 2 * _SWEEP_INPUTS


def _gguf_file(directory: Path, name: str) -> Path:
    path = directory / name
    path.write_bytes(make_minimal_gguf("llama"))
    return path


@pytest.mark.parametrize("name", ["model.gguf", "model.GGUF", "sha256-0f3a9c1e7b2d4a68"])
def test_llama_model_meta_reads_a_gguf_header_whatever_the_name(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, name: str
) -> None:
    seen: list[Path] = []

    def _read(path: Path) -> dict[str, str]:
        seen.append(path)
        return {"architecture": "llama"}

    monkeypatch.setattr(f"{_LLAMA_MODULE}.read_gguf_metadata", _read)
    model = _gguf_file(tmp_path, name)
    assert LLAMA.model_meta(model) == {"architecture": "llama"}
    assert seen == [model]


def _forbid_the_parser(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Fail any test that gives a file to the GGUF parser; the real header reader runs."""
    from lilbee.providers import gguf_meta

    def spawn(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("the parser must not run")

    monkeypatch.setattr("lilbee.core.system.default_cache_dir", lambda: tmp_path / "cache")
    gguf_meta._METADATA_CACHE.clear()
    gguf_meta._NO_ANSWER.clear()
    monkeypatch.setattr(
        "lilbee.providers.fleet.binary.resolve_gguf_parser", lambda: Path("/fake/gguf-parser")
    )
    monkeypatch.setattr("lilbee.providers.fleet.proc.run_bounded", spawn)


@pytest.mark.parametrize("name", ["model.gguf", "model.safetensors", "sha256-0f3a9c1e7b2d4a68"])
def test_llama_model_meta_skips_a_file_with_no_gguf_header(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, name: str
) -> None:
    _forbid_the_parser(monkeypatch, tmp_path)
    model = tmp_path / name
    model.write_bytes(b"{" + b"x" * 64)
    assert LLAMA.model_meta(model) is None


def test_llama_model_meta_skips_a_file_that_is_missing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _forbid_the_parser(monkeypatch, tmp_path)
    assert LLAMA.model_meta(tmp_path / "gone.gguf") is None


_BLOB_META = {
    "architecture": "llama",
    "context_length": "2048",
    "embedding_length": "512",
    "block_count": "8",
    "head_count": "8",
    "head_count_kv": "2",
    "pooling_type": "3",
}


def _launch_argv(role: WorkerRole, model: Path, monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Plan one launch with the llama adapter on a single 8 GiB CUDA card."""
    from lilbee.providers.fleet import planning
    from lilbee.providers.fleet.devices import DeviceProbe, FleetDevice

    gib = 1 << 30
    card = FleetDevice("CUDA", 0, "GPU0", 8 * gib, 7 * gib)
    monkeypatch.setattr(f"{_LLAMA_MODULE}.read_gguf_metadata", lambda path: dict(_BLOB_META))
    monkeypatch.setattr(f"{_LLAMA_MODULE}.resolve_llama_server", lambda: Path("/bin/llama-server"))
    monkeypatch.setattr(
        f"{_LLAMA_MODULE}.probe_devices",
        lambda binary: DeviceProbe(devices=[card], output="", spoke_protocol=True),
    )
    monkeypatch.setattr(f"{_LLAMA_MODULE}.engine_advertises", lambda binary, flag: True)
    monkeypatch.setattr(f"{_LLAMA_MODULE}.supports_memory_readback", lambda binary: True)
    planning.clear_read_device_cache()
    with planning._one_engine_per_pass(engine=LLAMA):
        argv = planning.build_single_role_launch(role, model, engine=LLAMA).argv
    planning.clear_read_device_cache()
    return [a.replace(str(model), "<MODEL>") for a in argv]


@pytest.mark.parametrize("role", [WorkerRole.CHAT, WorkerRole.EMBED])
def test_a_hash_named_blob_plans_the_launch_of_the_suffixed_file(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, role: WorkerRole
) -> None:
    suffixed = _gguf_file(tmp_path, "model.gguf")
    blob = _gguf_file(tmp_path, "sha256-0f3a9c1e7b2d4a6885c1d0e9f7a3b5c2")
    expected = _launch_argv(role, suffixed, monkeypatch)
    assert _launch_argv(role, blob, monkeypatch) == expected
    if role is WorkerRole.EMBED:
        assert "--pooling" in expected


def test_llama_assert_loadable_asks_the_gguf_parser_probe(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[str, str, str | None]] = []
    monkeypatch.setattr(f"{_LLAMA_MODULE}.assert_engine_can_load", lambda *args: calls.append(args))
    LLAMA.assert_loadable("org/repo", "m.gguf", "tok")
    assert calls == [("org/repo", "m.gguf", "tok")]


def test_llama_runtime_env_asks_the_server_runtime_env_about_its_binary(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: list[Path] = []

    def fake(binary: Path) -> dict[str, str]:
        seen.append(binary)
        return {"LD_LIBRARY_PATH": "/x"}

    monkeypatch.setattr(f"{_LLAMA_MODULE}.llama_server_runtime_env", fake)
    binary = Path("/b/llama-server")
    assert LLAMA.runtime_env(binary) == {"LD_LIBRARY_PATH": "/x"}
    assert seen == [binary]


_WHEEL_DIR = Path("/wheels/cudart")
_LDD_NO_CUDA = "\tlibstdc++.so.6 => /usr/lib/libstdc++.so.6 (0x00007f00)\n"
_LDD_CUDA = "\tlibcudart.so.12 => not found\n"


def _spawn_env(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, ldd: str | None, *entries: str
) -> tuple[Path, dict[str, str]]:
    """What the real CUDA rule gives a spawned LLAMA engine whose folder holds *entries*."""
    binary = tmp_path / "llama-server"
    binary.write_bytes(b"")
    for name in entries:
        (tmp_path / name).write_bytes(b"")
    monkeypatch.setattr(cuda_runtime.sys, "platform", "linux")
    monkeypatch.setattr(cuda_runtime, "_cuda_wheel_lib_dirs", lambda: [_WHEEL_DIR])
    monkeypatch.setattr(cuda_runtime, "ldd_output", lambda _binary, _env: ldd)
    monkeypatch.delenv("LD_LIBRARY_PATH", raising=False)
    return binary, dict(LLAMA.runtime_env(binary))


def test_a_build_with_no_cuda_gets_no_wheel_folder(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    binary, env = _spawn_env(monkeypatch, tmp_path, _LDD_NO_CUDA)
    assert env == {"LD_LIBRARY_PATH": str(binary.parent)}


def test_a_build_that_links_cuda_gets_the_wheel_folder_after_its_own(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    binary, env = _spawn_env(monkeypatch, tmp_path, _LDD_CUDA)
    assert env == {"LD_LIBRARY_PATH": f"{binary.parent}{os.pathsep}{_WHEEL_DIR}"}


def test_a_build_that_loads_the_cuda_module_at_run_time_gets_the_wheel_folder(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    binary, env = _spawn_env(monkeypatch, tmp_path, _LDD_NO_CUDA, "libggml-cuda.so")
    assert env == {"LD_LIBRARY_PATH": f"{binary.parent}{os.pathsep}{_WHEEL_DIR}"}


def test_llama_swap_extras_is_empty() -> None:
    launch = InstanceLaunch(role=WorkerRole.CHAT, argv=["/b"], env_overrides={}, model="m")
    assert LLAMA.swap_extras(launch) == {}


def test_llama_request_profile_holds_the_client_constants() -> None:
    profile = LLAMA.request_profile(WorkerRole.EMBED)
    assert dict(profile.embed_fields) == {"embd_normalize": -1}
    assert dict(profile.stream_fields) == {"return_progress": True}
    assert (profile.tokenize_path, profile.detokenize_path, profile.apply_template_path) == (
        "/tokenize",
        "/detokenize",
        "/apply-template",
    )
    assert profile.label == "llama-server"
    assert profile.reasoning_field == "reasoning_content"
    assert profile.context_overflow.search('{"type": "exceed_context_size_error"}')
    assert not profile.context_overflow.search("The request exceeds the available context size")
    assert not profile.context_overflow.search("bad request")
    assert profile.batch_overflow.search("input (4096 tokens) is too large to process")
    assert not profile.batch_overflow.search("out of memory")
    assert "llama-server b4391" in profile.unreadable_embedding_hint
