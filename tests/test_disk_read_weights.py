"""The weights an engine leaves on disk: the adapter rule, the estimate and the command line."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from lilbee.core.config import cfg
from lilbee.providers.base import ProviderError, ProviderErrorKind
from lilbee.providers.fleet import model_memory as model_memory_mod
from lilbee.providers.fleet import vram as vram_mod
from lilbee.providers.fleet.adapters import ROLE_SPECS, build_server_argv
from lilbee.providers.fleet.devices import FleetDevice
from lilbee.providers.fleet.engines import LLAMA
from lilbee.providers.fleet.engines import llama as llama_mod
from lilbee.providers.fleet.engines.base import LaunchRequest
from lilbee.providers.fleet.engines.choice import ADAPTERS
from lilbee.providers.fleet.memory_types import NO_DISK_TENSORS, DiskTensors, MemoryRequest
from lilbee.providers.roles import WorkerRole

TABLE = "per_layer_token_embd.weight"
OVER = 4 * 1024**3 + 1
ON_DISK = DiskTensors((TABLE,), OVER)


def _card(backend: str, *, unified: bool) -> FleetDevice:
    return FleetDevice(backend, 0, "card", 32 << 30, 32 << 30, unified=unified)


@pytest.fixture
def engine_view(monkeypatch: pytest.MonkeyPatch) -> dict[str, object]:
    """What the llama adapter reads about a model and its binary."""
    view: dict[str, object] = {"arch": "gemma4", "lists": True, "bytes": OVER}

    def _meta(_path: Path) -> dict[str, str] | None:
        return None if view["arch"] is None else {"architecture": str(view["arch"])}

    def _size(_path: Path, name: str) -> int:
        assert name == TABLE
        if isinstance(view["bytes"], Exception):
            raise view["bytes"]
        return int(str(view["bytes"]))

    monkeypatch.setattr(llama_mod, "read_gguf_metadata", _meta)
    monkeypatch.setattr(llama_mod, "engine_advertises", lambda _b, _f: view["lists"])
    monkeypatch.setattr(llama_mod, "tensor_bytes", _size)
    return view


def _read(devices: tuple[FleetDevice, ...] = ()) -> DiskTensors:
    return LLAMA.disk_tensors(Path("m.gguf"), Path("llama-server"), devices)


class TestLlamaRule:
    @pytest.mark.parametrize("arch", ["gemma4", "deepseek41", "hy_v4_flash", "qwen4exp"])
    def test_a_marked_architecture_leaves_its_table_on_disk(self, engine_view, arch) -> None:
        engine_view["arch"] = arch
        assert _read() == ON_DISK

    @pytest.mark.parametrize(
        ("key", "value"),
        [
            ("arch", "gemma3n"),
            ("arch", None),
            ("lists", False),
            ("bytes", 4 * 1024**3),
            ("bytes", 0),
            ("bytes", ProviderError("unreadable", kind=ProviderErrorKind.SERVER)),
            ("bytes", OSError("gone")),
        ],
    )
    def test_anything_else_is_loaded_whole(self, engine_view, key, value) -> None:
        engine_view[key] = value
        assert _read() == NO_DISK_TENSORS

    @pytest.mark.parametrize("backend", ["CUDA", "ROCm", "HIP", "Vulkan"])
    def test_an_integrated_card_without_mmap_loads_the_table(self, engine_view, backend) -> None:
        assert _read((_card(backend, unified=True),)) == NO_DISK_TENSORS

    @pytest.mark.parametrize(("backend", "unified"), [("MTL", True), ("CUDA", False)])
    def test_metal_and_discrete_cards_read_it_from_disk(
        self, engine_view, backend, unified
    ) -> None:
        assert _read((_card(backend, unified=unified),)) == ON_DISK

    @pytest.mark.parametrize("adapter", [a for a in ADAPTERS.values() if a.name != LLAMA.name])
    def test_no_other_engine_except_the_llama_builds_reads_from_disk(
        self, engine_view, adapter
    ) -> None:
        found = adapter.disk_tensors(Path("m.gguf"), Path("server"), ())
        assert found == NO_DISK_TENSORS


def _tensor(name: str, kind: int, dims: list[int]) -> dict[str, object]:
    return {"name": name, "nDimensions": len(dims), "dimensions": dims, "type": kind}


Q4_K = 12
# Q4_K packs 256 values into 144 bytes.
RAW = {"tensorInfos": [_tensor(TABLE, Q4_K, [256, 10]), _tensor("blk.0.w", Q4_K, [256, 4])]}
FILE_SIZE = 5000


@pytest.fixture
def parser_calls(monkeypatch: pytest.MonkeyPatch) -> list[list[str]]:
    """A parser that records each command line and answers with a fixed model."""
    calls: list[list[str]] = []

    def _parser(argv: list[str], _path: str) -> str:
        calls.append(argv)
        if "--raw" in argv:
            return json.dumps(RAW)
        item = {"ram": {"uma": 0, "nonuma": 0}, "vrams": [{"uma": 700, "nonuma": 700}]}
        return json.dumps({"metadata": {"fileSize": FILE_SIZE}, "estimate": {"items": [item]}})

    vram_mod._cached_footprint.cache_clear()
    vram_mod._cached_repacked_bytes.cache_clear()
    vram_mod._cached_tensor_bytes.cache_clear()
    monkeypatch.setattr(vram_mod, "resolve_gguf_parser", lambda: Path("/fake/gguf-parser"))
    monkeypatch.setattr(vram_mod, "_run_parser", _parser)
    monkeypatch.setattr(
        model_memory_mod, "estimate_instance_footprint", vram_mod.estimate_instance_footprint
    )
    return calls


@pytest.fixture
def model(tmp_path: Path) -> Path:
    path = tmp_path / "m.gguf"
    path.write_bytes(b"GGUF")
    return path


class TestTensorSizes:
    def test_one_named_tensor_is_sized_from_the_header(self, parser_calls, model) -> None:
        assert vram_mod.tensor_bytes(model, TABLE) == 10 * 144

    def test_a_missing_tensor_has_no_bytes(self, parser_calls, model) -> None:
        assert vram_mod.tensor_bytes(model, "absent") == 0

    def test_a_skipped_tensor_is_not_repacked(self, parser_calls, model) -> None:
        assert vram_mod.repacked_weight_bytes(model) == 14 * 144
        assert vram_mod.repacked_weight_bytes(model, (TABLE,)) == 4 * 144

    def test_an_unreadable_table_is_a_user_facing_error(
        self, parser_calls, model, monkeypatch
    ) -> None:
        monkeypatch.setattr(vram_mod, "_run_parser", lambda _argv, _path: "{}")
        with pytest.raises(ProviderError, match="unreadable output"):
            vram_mod.tensor_bytes(model, TABLE)


class TestEstimate:
    def test_the_table_is_placed_off_the_card_and_off_the_mapped_weights(
        self, parser_calls, model
    ) -> None:
        request = MemoryRequest(
            model,
            ctx=64,
            slots=1,
            gpu_layers=-1,
            flash_attn=False,
            kv_cache_type=cfg.kv_cache_type,
            expert_offload=("exps",),
            disk_tensors=DiskTensors((TABLE,), 1000),
        )
        estimate = model_memory_mod.estimate_gguf(request)
        assert estimate.mapped_weights_bytes == FILE_SIZE - 1000
        estimate_argv = next(argv for argv in parser_calls if "--raw" not in argv)
        override = estimate_argv[estimate_argv.index("--override-tensor") + 1]
        assert override == r"exps=CPU,^per_layer_token_embd\.weight$=CPU"

    def test_a_cpu_load_does_not_repack_the_table(self, parser_calls, model) -> None:
        request = MemoryRequest(
            model,
            ctx=64,
            slots=1,
            gpu_layers=-1,
            flash_attn=False,
            kv_cache_type=cfg.kv_cache_type,
            on_cpu=True,
            disk_tensors=DiskTensors((TABLE,), 1000),
        )
        estimate = model_memory_mod.estimate_gguf(request)
        assert estimate.mapped_weights_bytes == FILE_SIZE - 1000 + 4 * 144


class TestCommandLine:
    def _argv(self, *, lazy_read: bool) -> list[str]:
        return build_server_argv(
            binary=Path("/bin/llama-server"),
            spec=ROLE_SPECS[WorkerRole.CHAT],
            model_path=Path("/models/chat.gguf"),
            devices=(0,),
            n_gpu_layers=-1,
            slots=1,
            ctx_per_slot=4096,
            lazy_read=lazy_read,
        )

    def test_a_disk_read_launch_names_the_engine_default(self) -> None:
        argv = self._argv(lazy_read=True)
        assert argv[argv.index("--lazy-mode") + 1] == "auto"

    @pytest.mark.parametrize(
        ("on_disk", "sent"), [(DiskTensors((TABLE,), 1), True), (NO_DISK_TENSORS, False)]
    )
    def test_the_adapter_names_it_only_for_a_launch_that_reads_from_disk(
        self, on_disk: DiskTensors, sent: bool
    ) -> None:
        request = LaunchRequest(
            binary=Path("/bin/llama-server"),
            model_path=Path("/models/chat.gguf"),
            devices=(0,),
            n_gpu_layers=-1,
            slots=1,
            ctx_per_slot=4096,
            disk_tensors=on_disk,
        )
        argv = LLAMA.launch_argv(ROLE_SPECS[WorkerRole.CHAT], request)
        assert ("--lazy-mode" in argv) is sent

    def test_expert_offload_and_the_disk_read_share_one_launch(self) -> None:
        request = LaunchRequest(
            binary=Path("/bin/llama-server"),
            model_path=Path("/models/chat.gguf"),
            devices=(0,),
            n_gpu_layers=-1,
            slots=1,
            ctx_per_slot=4096,
            expert_offload=("exps",),
            disk_tensors=DiskTensors((TABLE,), 1),
        )
        argv = LLAMA.launch_argv(ROLE_SPECS[WorkerRole.CHAT], request)
        assert "exps" in argv[argv.index("--override-tensor") + 1]
        assert argv[argv.index("--lazy-mode") + 1] == "auto"

    def test_any_other_launch_is_unchanged(self) -> None:
        assert "--lazy-mode" not in self._argv(lazy_read=False)

    def test_the_table_is_never_sent_as_a_tensor_override(self) -> None:
        assert "--override-tensor" not in self._argv(lazy_read=True)
