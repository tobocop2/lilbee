"""Every engine call site uses the engine it is given and keeps what the engine returns.

A site that calls the llama adapter instead of its engine argument fails here. The spy engine
differs from llama.cpp on every member, so each test asserts a value only the spy can produce.
"""

from __future__ import annotations

import dataclasses
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest

from lilbee.app.engine_choice import BookReading, EngineBook, resolve_engines
from lilbee.catalog.compat import classify, lists
from lilbee.catalog.runnable import session_host
from lilbee.catalog.types import DeclaredArch, ModelCompat
from lilbee.core.config import cfg
from lilbee.core.health_warnings import WarningCode
from lilbee.data.ingest import adaptive
from lilbee.providers import engine_params
from lilbee.providers.base import ProviderError, ProviderErrorKind
from lilbee.providers.fleet import ctx as fleet_ctx
from lilbee.providers.fleet import placement, planning, replicas
from lilbee.providers.fleet import provider as provider_module
from lilbee.providers.fleet.adapters import LLAMA_SPEC_VALUES
from lilbee.providers.fleet.client import LlamaServerClient
from lilbee.providers.fleet.devices import DeviceProbe, FleetDevice
from lilbee.providers.fleet.engines import LLAMA
from lilbee.providers.fleet.engines.base import EngineName, RequestProfile
from lilbee.providers.fleet.engines.choice import ADAPTERS, NoEngineError
from lilbee.providers.fleet.launch import InstanceLaunch
from lilbee.providers.fleet.memory_types import (
    NO_DISK_TENSORS,
    DiskTensors,
    MemoryEstimate,
    MemoryKind,
    MemoryRequest,
)
from lilbee.providers.fleet.model_memory import UNKNOWN_SIZE_RESERVE_BYTES, fixed_weights_estimate
from lilbee.providers.fleet.placement import InstancePlan, ModelPlacementInput
from lilbee.providers.fleet.provider import FleetProvider
from lilbee.providers.roles import EngineBackend, RoleTarget, RunsOn, WorkerRole
from lilbee.providers.routing_provider import RoutingProvider
from tests._fleet_engines import engines_for_all_roles
from tests.conformance.fake_adapter import BundledFakeAdapter

SPY_META = {"architecture": "spyarch", "context_length": "4096", "expert_count": "8"}
SPY_ENV = {"SPY_RUNTIME": "1"}
SPY_EXTRAS = {"checkEndpoint": "/spy-live"}
SPY_DEVICE = FleetDevice("CUDA", 3, "spy-gpu", 8 << 30, 8 << 30)
BYTES_PER_CTX = 1024


def _mixed_book(spy: Any) -> dict[WorkerRole, Any]:
    """Chat on the spy engine and every other role on llama.cpp: two roles on two adapters."""
    return {**engines_for_all_roles(LLAMA), WorkerRole.CHAT: spy}


class SpyEngine(BundledFakeAdapter):
    """An engine that answers every member with a value llama.cpp never returns."""

    name = "spy-engine"
    architectures = frozenset({"spyarch"})
    memory_kind = MemoryKind.FIXED_RESERVE

    def __init__(self, binary: Path, *, devices: tuple[FleetDevice, ...] = (SPY_DEVICE,)) -> None:
        self._binary = binary
        self._devices = list(devices)
        self.probed: list[Path] = []
        self.sized: list[MemoryRequest] = []
        self.meta_paths: list[Path] = []
        self.env_binaries: list[Path] = []
        self.readback_asked = 0

    def binary(self) -> Path:
        return self._binary

    def discover_devices(self, binary: Path) -> DeviceProbe:
        self.probed.append(binary)
        return DeviceProbe(
            devices=list(self._devices),
            output="",
            spoke_protocol=False,
            backend=EngineBackend.CUDA,
        )

    def estimate_memory(self, request: MemoryRequest) -> MemoryEstimate:
        self.sized.append(request)
        size = request.ctx * request.slots * BYTES_PER_CTX
        split = tuple(size // 2 for _ in request.tensor_split) or (size,)
        return MemoryEstimate(
            kind=self.memory_kind,
            device_bytes=size,
            host_bytes=size + 7,
            shared_bytes=size,
            per_device=split,
        )

    def model_meta(self, path: Path) -> dict[str, str] | None:
        self.meta_paths.append(path)
        return dict(SPY_META)

    def runtime_env(self, binary: Path) -> Mapping[str, str]:
        self.env_binaries.append(binary)
        return SPY_ENV

    def target_env(self, target: Any, cards: int) -> Mapping[str, str]:
        return {}

    def swap_extras(self, launch: Any) -> Mapping[str, Any]:
        return SPY_EXTRAS

    def check_readback(self, binary: Path) -> bool:
        return True

    def supports_fit_target(self, binary: Path) -> bool:
        return True

    def supports_shared_kv(self, binary: Path) -> bool:
        return True

    def launch_argv(self, spec: Any, request: Any) -> list[str]:
        return [
            str(request.binary),
            "--spy-weights",
            str(request.model_path),
            f"--spy-window={request.ctx_per_slot * request.slots}",
            f"--spy-readback={request.memory_endpoint}",
            f"--spy-fit={request.fit_target_mib}",
            f"--spy-kv={request.kv_unified_per_slot}",
            f"--spy-moe={bool(request.expert_offload)}",
            *spec.extra_args,
        ]


class BinarylessSpy(SpyEngine):
    """A spy whose binary is missing."""

    def binary(self) -> Path:
        raise ProviderError("spy binary missing", kind=ProviderErrorKind.NOT_FOUND)


@pytest.fixture
def model_file(tmp_path: Path) -> Path:
    path = tmp_path / "model.safetensors"
    path.write_bytes(b"x" * 4096)
    return path


@pytest.fixture
def spy(tmp_path: Path, model_file: Path, monkeypatch: pytest.MonkeyPatch) -> SpyEngine:
    binary = tmp_path / "spy-engine"
    binary.write_bytes(b"spy")
    planning.clear_read_device_cache()
    monkeypatch.setattr(engine_params, "resolve_model_path", lambda ref: model_file)
    monkeypatch.setattr(
        "lilbee.providers.gguf_meta.read_expert_tensor_names",
        lambda _path, _count: ("blk.0.ffn_up_exps.weight",),
    )
    monkeypatch.setattr(cfg, "cpu_moe", True)
    monkeypatch.setattr(cfg, "n_cpu_moe", None)
    monkeypatch.setattr(cfg, "num_ctx", None)
    monkeypatch.setattr(cfg, "gpu_memory_fraction", 1.0)
    yield SpyEngine(binary)
    planning.clear_read_device_cache()


class UnsizedSpy(SpyEngine):
    """A spy that cannot read the model's size and answers with the unknown-size reserve."""

    def estimate_memory(self, request: MemoryRequest) -> MemoryEstimate:
        return fixed_weights_estimate(None)


@pytest.fixture
def unsized_spy(spy: SpyEngine) -> UnsizedSpy:
    return UnsizedSpy(spy.binary())


class FlakySpy(SpyEngine):
    """A spy whose first probe lists no device, as a transient init error does."""

    def discover_devices(self, binary: Path) -> DeviceProbe:
        probe = super().discover_devices(binary)
        if len(self.probed) == 1:
            return DeviceProbe(devices=[], output="", spoke_protocol=True)
        return probe


def _binaryless(spy: SpyEngine) -> BinarylessSpy:
    return BinarylessSpy(spy._binary)


class TestCatalogCompat:
    @pytest.mark.parametrize(
        ("architecture", "verdict"),
        [("spyarch", ModelCompat.SUPPORTED), ("llama", ModelCompat.UNSUPPORTED)],
    )
    def test_the_engine_decides_the_verdict(
        self,
        spy: SpyEngine,
        monkeypatch: pytest.MonkeyPatch,
        architecture: str,
        verdict: ModelCompat,
    ) -> None:
        monkeypatch.setattr(spy, "formats", frozenset({"gguf"}), raising=False)
        declared = DeclaredArch(gguf=architecture)
        assert classify(declared, None, [spy], session_host()) is verdict


class TestDeviceReads:
    def test_enumerate_fleet_devices_reads_the_engine_devices(self, spy: SpyEngine) -> None:
        assert adaptive.enumerate_fleet_devices(spy) == [SPY_DEVICE]
        assert spy.probed == [spy.binary()]

    def test_gpu_device_count_counts_the_engine_devices(self, spy: SpyEngine) -> None:
        planning.clear_read_device_cache()
        two = SpyEngine(
            spy.binary(), devices=(SPY_DEVICE, dataclasses.replace(SPY_DEVICE, index=4))
        )
        assert replicas.gpu_device_count(two) == 2

    def test_gpu_device_count_is_one_without_an_engine_binary(self, spy: SpyEngine) -> None:
        planning.clear_read_device_cache()
        assert replicas.gpu_device_count(_binaryless(spy)) == 1

    def test_gpu_device_count_reads_the_cards_again_once_the_binary_is_installed(
        self, spy: SpyEngine
    ) -> None:
        """A count read with no binary is not kept: the engine counts its cards once installed."""

        class LateBinary(SpyEngine):
            installed = False

            def binary(self) -> Path:
                if not self.installed:
                    raise ProviderError("spy binary missing")
                return super().binary()

        late = LateBinary(
            spy.binary(), devices=(SPY_DEVICE, dataclasses.replace(SPY_DEVICE, index=4))
        )
        planning.clear_read_device_cache()
        assert replicas.gpu_device_count(late) == 1
        late.installed = True
        assert replicas.gpu_device_count(late) == 2
        planning.clear_read_device_cache()

    def test_gpu_device_count_is_one_when_the_engine_cannot_load(
        self, spy: SpyEngine, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A sizing read needs no engine: a missing DLL sizes as a GPU-less host."""
        from lilbee.providers.fleet.devices import EngineDllMissingError

        def cannot_load(_binary: Path, _engine: object) -> None:
            raise EngineDllMissingError("DLL missing")

        planning.clear_read_device_cache()
        monkeypatch.setattr(planning, "resolve_devices", cannot_load)
        assert replicas.gpu_device_count(spy) == 1
        planning.clear_read_device_cache()

    def test_gpu_device_count_is_one_when_the_engine_dies_on_an_illegal_instruction(
        self, spy: SpyEngine, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A build this CPU cannot run sizes as a GPU-less host, as a missing DLL does."""
        from lilbee.providers.fleet.devices import EngineIllegalInstructionError

        def cannot_run(_binary: Path, _engine: object) -> None:
            raise EngineIllegalInstructionError("illegal instruction")

        planning.clear_read_device_cache()
        monkeypatch.setattr(planning, "resolve_devices", cannot_run)
        assert replicas.gpu_device_count(spy) == 1
        planning.clear_read_device_cache()

    def test_gpu_device_count_reads_the_cards_again_once_the_runtime_is_installed(
        self, spy: SpyEngine, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A count read while the DLL was missing is not kept: a live process sees both cards."""
        from lilbee.providers.fleet.devices import EngineDllMissingError

        def cannot_load(_binary: Path, _engine: object) -> None:
            raise EngineDllMissingError("DLL missing")

        planning.clear_read_device_cache()
        monkeypatch.setattr(planning, "resolve_devices", cannot_load)
        assert replicas.gpu_device_count(spy) == 1
        two_cards = [SPY_DEVICE, dataclasses.replace(SPY_DEVICE, index=4)]
        monkeypatch.setattr(planning, "resolve_devices", lambda _binary, _engine: two_cards)
        assert replicas.gpu_device_count(spy) == 2
        planning.clear_read_device_cache()

    def test_a_sync_that_needs_no_engine_plans_with_an_engine_that_cannot_load(
        self, spy: SpyEngine, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Sync on an empty library starts no engine, so a missing DLL must not stop its plan."""
        from lilbee.data.ingest import fanout
        from lilbee.providers.fleet.devices import EngineDllMissingError

        def cannot_load(_binary: Path, _engine: object) -> None:
            raise EngineDllMissingError("DLL missing")

        services = SimpleNamespace(
            engines=SimpleNamespace(for_role=lambda _role: SimpleNamespace(adapter=spy))
        )
        planning.clear_read_device_cache()
        monkeypatch.setattr("lilbee.app.services._state.singleton", services)
        monkeypatch.setattr(planning, "resolve_devices", cannot_load)
        assert fanout.plan_fanout() == []
        planning.clear_read_device_cache()

    def test_gpu_device_count_still_raises_a_wedged_probe(
        self, spy: SpyEngine, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def wedged(_binary: Path, _engine: object) -> None:
            raise ProviderError("probe timed out")

        planning.clear_read_device_cache()
        monkeypatch.setattr(planning, "resolve_devices", wedged)
        with pytest.raises(ProviderError, match="probe timed out"):
            replicas.gpu_device_count(spy)
        planning.clear_read_device_cache()

    def test_probed_devices_and_backend_come_from_the_engine(self, spy: SpyEngine) -> None:
        assert planning.probed_devices(spy) == (SPY_DEVICE,)
        assert planning.engine_backend(spy) is EngineBackend.CUDA
        assert spy.probed == [spy.binary()]

    def test_reads_degrade_when_the_engine_has_no_binary(self, spy: SpyEngine) -> None:
        gone = _binaryless(spy)
        assert planning.probed_devices(gone) == ()
        assert planning.engine_backend(gone) is EngineBackend.UNKNOWN
        assert planning.placeable_total_vram(gone) == 0
        assert planning._live_sizing_devices(gone) == []
        assert planning._engine_binary(gone) is None
        assert planning._engine_identity(gone) == planning._NO_ENGINE_BINARY

    def test_sizing_reads_use_the_engine_devices(self, spy: SpyEngine) -> None:
        assert planning.placeable_total_vram(spy) == SPY_DEVICE.total_bytes
        assert planning._live_sizing_devices(spy) == [SPY_DEVICE]
        assert planning._engine_binary(spy) == spy.binary()

    def test_the_identity_is_the_engine_binary(self, spy: SpyEngine) -> None:
        assert planning._engine_identity(spy).startswith(f"{spy.binary()}@")

    def test_probe_engine_devices_reads_the_engine(self, spy: SpyEngine) -> None:
        reading = planning._probe_engine_devices(spy)
        assert reading.devices == [SPY_DEVICE]
        assert reading.backend is EngineBackend.CUDA
        assert spy.probed[0] == spy.binary()

    def test_an_empty_answer_is_asked_again_of_the_same_engine(
        self, spy: SpyEngine, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import lilbee.providers.fleet.gpu_hardware as gpu_hardware

        monkeypatch.setattr(gpu_hardware, "installed_gpu_vendor_ids", lambda: {"10de"})
        monkeypatch.setattr(planning.time, "sleep", lambda seconds: None)
        flaky = FlakySpy(spy._binary)
        assert planning.resolve_devices(flaky.binary(), flaky) == [SPY_DEVICE]
        assert flaky.probed == [flaky.binary(), flaky.binary()]

    def test_resolve_devices_probes_the_engine(self, spy: SpyEngine) -> None:
        assert planning.resolve_devices(spy.binary(), spy) == [SPY_DEVICE]

    def test_resolve_placement_plan_reports_the_engine_devices(self, spy: SpyEngine) -> None:
        resolved = planning.resolve_placement_plan(None, engines=engines_for_all_roles(spy))
        assert resolved.engine_backend is EngineBackend.CUDA
        assert [d.name for d in resolved.devices] == ["spy-gpu"]
        assert resolved.unanswered_engine is None

    @pytest.mark.parametrize(
        ("spoke", "has_listing", "named"),
        [(False, True, EngineName.LLAMA), (True, True, None), (False, False, None)],
        ids=["silent-probe", "answered", "no-listing"],
    )
    def test_the_plan_names_an_engine_whose_listing_did_not_answer(
        self,
        spy: SpyEngine,
        monkeypatch: pytest.MonkeyPatch,
        spoke: bool,
        has_listing: bool,
        named: EngineName | None,
    ) -> None:
        import lilbee.providers.fleet.gpu_hardware as gpu_hardware
        from lilbee.providers.fleet import gpu_select

        class Listing(SpyEngine):
            name = EngineName.LLAMA.value

            def discover_devices(self, binary: Path) -> DeviceProbe:
                return DeviceProbe([], "", spoke_protocol=spoke, has_listing=has_listing)

        monkeypatch.setattr(gpu_hardware, "installed_gpu_vendor_ids", lambda: set())
        monkeypatch.setattr(gpu_select, "_enumerate_vulkan_devices", lambda: [])
        planning.clear_read_device_cache()
        resolved = planning.resolve_placement_plan(
            None, engines=engines_for_all_roles(Listing(spy.binary()))
        )
        assert resolved.unanswered_engine == named


class TestPlansAskTheEngine:
    def test_plan_all_launches_probes_the_engine(self, spy: SpyEngine) -> None:
        planning.plan_all_launches(engines=engines_for_all_roles(spy))
        assert spy.probed
        assert set(spy.probed) == {spy.binary()}

    def test_the_placement_view_runs_no_canary(
        self, spy: SpyEngine, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        asked: list[WorkerRole] = []
        monkeypatch.setattr(cfg, "chat_model", "org/repo/spy.gguf")
        monkeypatch.setattr(planning, "gates", lambda _name, _role: True)
        monkeypatch.setattr(
            planning.canary, "require_pass", lambda _engine, role, *_a: asked.append(role)
        )
        resolved = planning.resolve_placement_plan(None, engines=engines_for_all_roles(spy))
        assert resolved.instances
        assert asked == []
        planning.plan_all_launches(engines=engines_for_all_roles(spy))
        assert asked

    def test_plan_all_launches_needs_the_engine_binary(self, spy: SpyEngine) -> None:
        with pytest.raises(ProviderError, match="spy binary missing"):
            planning.plan_all_launches(engines=engines_for_all_roles(_binaryless(spy)))

    def test_plan_launches_builds_the_engine_argv(
        self, spy: SpyEngine, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(cfg, "chat_model", "org/repo/spy.gguf")
        plan = planning.plan_launches(
            (WorkerRole.CHAT,),
            {SPY_DEVICE.index: SPY_DEVICE},
            [SPY_DEVICE],
            engines=engines_for_all_roles(spy),
        )
        assert plan.launches
        assert all(launch.argv[0] == str(spy.binary()) for launch in plan.launches)
        assert any("--spy-weights" in launch.argv for launch in plan.launches)


class TestMemoryEstimates:
    def test_fit_single_ctx_takes_the_engine_footprint(
        self, spy: SpyEngine, model_file: Path
    ) -> None:
        ctx = fleet_ctx.fit_single_ctx(
            model_file,
            engine=spy,
            meta=dict(SPY_META),
            slots=1,
            available_bytes=2048 * BYTES_PER_CTX,
            gpu_layers=-1,
            flash_attn=False,
            kv_cache_type=cfg.kv_cache_type,
            unified=False,
            on_cpu=False,
            ctx_ceiling=4096,
            expert_offload=(),
            mtp_layers=0,
        )
        assert spy.sized
        assert ctx * BYTES_PER_CTX <= 2048 * BYTES_PER_CTX < (ctx + 2048) * BYTES_PER_CTX

    def test_fit_split_ctx_takes_the_engine_per_device_shares(
        self, spy: SpyEngine, model_file: Path
    ) -> None:
        budget = 1024 * BYTES_PER_CTX
        ctx = fleet_ctx.fit_split_ctx(
            model_file,
            engine=spy,
            meta=dict(SPY_META),
            slots=1,
            ratio=(1, 1),
            per_device_budget_bytes=[budget, budget],
            gpu_layers=-1,
            flash_attn=False,
            kv_cache_type=cfg.kv_cache_type,
            ctx_ceiling=4096,
            expert_offload=(),
            mtp_layers=0,
        )
        assert spy.sized
        assert all(r.tensor_split == (1, 1) for r in spy.sized)
        assert ctx * BYTES_PER_CTX // 2 <= budget

    def test_fit_slots_takes_the_engine_footprint(self, spy: SpyEngine, model_file: Path) -> None:
        slots = planning._fit_slots(
            8,
            WorkerRole.EMBED,
            model_file,
            1000,
            mmproj_path=None,
            unified=False,
            budget=3 * 1000 * BYTES_PER_CTX,
            engine=spy,
        )
        assert slots == 3

    def test_chat_host_estimate_is_the_engine_host_bytes(
        self, spy: SpyEngine, model_file: Path
    ) -> None:
        assert planning._chat_host_estimate(model_file, 100, 2, spy) == 100 * 2 * BYTES_PER_CTX + 7

    def test_an_unsized_chat_has_no_host_estimate_to_compare_a_spill_against(
        self, unsized_spy: SpyEngine, model_file: Path
    ) -> None:
        assert planning._chat_host_estimate(model_file, 100, 2, unsized_spy) == 0

    def test_an_unknown_size_role_carries_the_reserve_as_host_bytes(
        self, unsized_spy: SpyEngine
    ) -> None:
        placed = planning._estimate_role(WorkerRole.EMBED, "embed-ref", engine=unsized_spy)
        assert not placed.size_known
        assert placed.est_ram_bytes == UNKNOWN_SIZE_RESERVE_BYTES

    def test_an_unknown_size_model_is_refused_on_a_host_smaller_than_its_reserve(
        self, unsized_spy: SpyEngine, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(planning, "_host_bytes_must_be_resident", lambda *_a: True)

        def admitted(total_gib: int) -> object:
            monkeypatch.setattr(planning, "total_system_memory", lambda: total_gib << 30)
            return planning._estimate_or_fallback(
                WorkerRole.EMBED,
                "embed-ref",
                engine=unsized_spy,
                unified_budget=None,
                chat_reservation=0,
                device_count=0,
                total_vram=0,
                skipped_not_installed={},
            )

        assert admitted(64) is not None
        assert admitted(4) is None

    def test_declared_reserve_is_the_engine_figure(self, spy: SpyEngine, model_file: Path) -> None:
        request = MemoryRequest(
            model_path=model_file,
            ctx=10,
            slots=1,
            gpu_layers=0,
            flash_attn=False,
            kv_cache_type=cfg.kv_cache_type,
        )
        assert planning._declared_reserve(spy, request, unified=False) == 10 * BYTES_PER_CTX

    @pytest.mark.parametrize("failure", [ProviderError("no estimate"), OSError("gone")])
    def test_declared_reserve_is_zero_when_the_engine_cannot_estimate(
        self,
        spy: SpyEngine,
        model_file: Path,
        failure: Exception,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        def _fail(request: MemoryRequest) -> MemoryEstimate:
            raise failure

        monkeypatch.setattr(spy, "estimate_memory", _fail)
        request = MemoryRequest(
            model_path=model_file,
            ctx=10,
            slots=1,
            gpu_layers=0,
            flash_attn=False,
            kv_cache_type=cfg.kv_cache_type,
        )
        assert planning._declared_reserve(spy, request, unified=False) == 0

    def test_estimate_role_charges_the_engine_footprint_at_the_engine_window(
        self, spy: SpyEngine
    ) -> None:
        placed = planning._estimate_role(WorkerRole.EMBED, "embed-ref", engine=spy, slots=2)
        assert spy.meta_paths
        last = spy.sized[-1]
        assert last.ctx == engine_params.resolve_embed_ctx(SPY_META, last.model_path)
        assert placed.est_vram_bytes == last.ctx * 2 * BYTES_PER_CTX

    def test_peak_estimator_returns_the_engine_per_device_shares(self, spy: SpyEngine) -> None:
        estimate = planning._peak_estimator(
            {WorkerRole.EMBED: "embed-ref"}, engines_for_all_roles(spy)
        )
        shares = estimate(WorkerRole.EMBED, (1, 1), ())
        assert spy.sized[-1].tensor_split == (1, 1)
        assert shares == spy.estimate_memory(spy.sized[-1]).per_device
        assert spy.sized[-1].expert_offload  # the engine's metadata names experts

    def test_peak_estimator_sizes_the_window_from_the_engine_metadata(
        self, spy: SpyEngine, monkeypatch
    ) -> None:
        # A chunk window above the fallback context, so the header's context decides it.
        monkeypatch.setattr(cfg, "chunk_size", 3000)
        planning._peak_estimator({WorkerRole.EMBED: "embed-ref"}, engines_for_all_roles(spy))(
            WorkerRole.EMBED, (1, 1), ()
        )
        model_path = spy.sized[-1].model_path
        from_header = engine_params.resolve_embed_ctx(SPY_META, model_path)
        assert spy.sized[-1].ctx == planning.apply_ctx_downshift(WorkerRole.EMBED, from_header)
        assert from_header != engine_params.resolve_embed_ctx(None, model_path)

    def test_split_ctx_objective_targets_the_engine_window(self, spy: SpyEngine) -> None:
        fitter, target = planning._chat_split_ctx_objective(
            {WorkerRole.CHAT: "chat-ref"}, engines_for_all_roles(spy)
        )
        assert fitter is not None
        assert spy.meta_paths
        assert target == planning._placement_estimate_ctx(
            WorkerRole.CHAT, spy.meta_paths[0], dict(SPY_META), engine=spy
        )
        assert target == 4096


class TestEveryEstimateNamesItsRole:
    """Each planner site that sizes an instance says which role the instance serves."""

    @pytest.mark.parametrize("role", [WorkerRole.CHAT, WorkerRole.EMBED, WorkerRole.RERANK])
    def test_the_slot_fit_names_the_role(
        self, spy: SpyEngine, model_file: Path, role: WorkerRole
    ) -> None:
        planning._fit_slots(
            4, role, model_file, 100, mmproj_path=None, unified=False, budget=1 << 40, engine=spy
        )
        assert {request.role for request in spy.sized} == {role}

    def test_the_chat_host_estimate_names_chat(self, spy: SpyEngine, model_file: Path) -> None:
        planning._chat_host_estimate(model_file, 100, 2, spy)
        assert [request.role for request in spy.sized] == [WorkerRole.CHAT]

    @pytest.mark.parametrize("role", [WorkerRole.CHAT, WorkerRole.EMBED, WorkerRole.RERANK])
    def test_the_placement_estimate_names_the_role(self, spy: SpyEngine, role: WorkerRole) -> None:
        planning._estimate_role(role, "ref", engine=spy, slots=1)
        assert spy.sized[-1].role is role

    @pytest.mark.parametrize(
        ("role", "gpu_layers", "ubatch"),
        [
            (WorkerRole.CHAT, None, 1024),
            (WorkerRole.CHAT, 0, None),
            (WorkerRole.EMBED, None, None),
        ],
    )
    def test_the_placement_estimate_sizes_the_chat_micro_batch(
        self, spy: SpyEngine, role: WorkerRole, gpu_layers: int | None, ubatch: int | None
    ) -> None:
        planning._estimate_role(role, "ref", engine=spy, slots=1, gpu_layers=gpu_layers)
        assert spy.sized[-1].ubatch_size == ubatch

    @pytest.mark.parametrize("role", [WorkerRole.CHAT, WorkerRole.EMBED, WorkerRole.RERANK])
    def test_the_split_peak_names_the_role(self, spy: SpyEngine, role: WorkerRole) -> None:
        planning._peak_estimator({role: "ref"}, engines_for_all_roles(spy))(role, (1, 1), ())
        assert spy.sized[-1].role is role

    @pytest.mark.parametrize(
        ("role", "ubatch"),
        [(WorkerRole.CHAT, 1024), (WorkerRole.EMBED, None), (WorkerRole.RERANK, None)],
    )
    def test_the_split_peak_sizes_the_chat_micro_batch(
        self, spy: SpyEngine, role: WorkerRole, ubatch: int | None
    ) -> None:
        planning._peak_estimator({role: "ref"}, engines_for_all_roles(spy))(role, (1, 1), ())
        assert spy.sized[-1].ubatch_size == ubatch

    @pytest.mark.parametrize("role", [WorkerRole.CHAT, WorkerRole.EMBED, WorkerRole.RERANK])
    def test_the_declared_reserve_of_a_launch_names_the_role(
        self, spy: SpyEngine, role: WorkerRole
    ) -> None:
        device = {SPY_DEVICE.index: SPY_DEVICE}
        plan = InstancePlan(role=role, devices=(SPY_DEVICE.index,))
        planning._launch_for(plan, "ref", device, engine=spy)
        assert spy.sized[-1].role is role

    @pytest.mark.parametrize(
        ("target", "on_cpu"),
        [(RoleTarget.CPU, True), (RoleTarget.GPU, False), (RoleTarget.NPU, False)],
    )
    def test_the_declared_reserve_of_a_launch_names_its_device(
        self, spy: SpyEngine, target: RoleTarget, on_cpu: bool
    ) -> None:
        plan = InstancePlan(role=WorkerRole.CHAT, devices=(SPY_DEVICE.index,), target=target)
        planning._launch_for(plan, "ref", {SPY_DEVICE.index: SPY_DEVICE}, engine=spy)
        assert spy.sized[-1].on_cpu is on_cpu

    def test_the_single_context_fit_names_chat(self, spy: SpyEngine, model_file: Path) -> None:
        fleet_ctx.fit_single_ctx(
            model_file,
            engine=spy,
            meta=dict(SPY_META),
            slots=1,
            available_bytes=2048 * BYTES_PER_CTX,
            gpu_layers=-1,
            flash_attn=False,
            kv_cache_type=cfg.kv_cache_type,
            unified=False,
            on_cpu=False,
            ctx_ceiling=4096,
            expert_offload=(),
            mtp_layers=0,
        )
        assert {request.role for request in spy.sized} == {WorkerRole.CHAT}

    @pytest.mark.parametrize(
        ("role", "ubatch"),
        [(WorkerRole.CHAT, 1024), (WorkerRole.EMBED, None), (WorkerRole.VISION, None)],
    )
    def test_every_estimate_of_a_launch_carries_the_micro_batch_the_launch_sends(
        self, spy: SpyEngine, role: WorkerRole, ubatch: int | None
    ) -> None:
        plan = InstancePlan(role=role, devices=(SPY_DEVICE.index,))
        planning._launch_for(plan, "ref", {SPY_DEVICE.index: SPY_DEVICE}, engine=spy)
        assert len(spy.sized) >= 2
        assert {request.ubatch_size for request in spy.sized} == {ubatch}

    @pytest.mark.parametrize(
        ("unified", "gpu_layers", "ubatch"),
        [(False, -1, 1024), (True, -1, None), (False, 0, None)],
    )
    def test_the_single_context_fit_sizes_the_chat_micro_batch(
        self,
        spy: SpyEngine,
        model_file: Path,
        unified: bool,
        gpu_layers: int,
        ubatch: int | None,
    ) -> None:
        fleet_ctx.fit_single_ctx(
            model_file,
            engine=spy,
            meta=dict(SPY_META),
            slots=1,
            available_bytes=2048 * BYTES_PER_CTX,
            gpu_layers=gpu_layers,
            flash_attn=False,
            kv_cache_type=cfg.kv_cache_type,
            unified=unified,
            on_cpu=False,
            ctx_ceiling=4096,
            expert_offload=(),
            mtp_layers=0,
        )
        assert {request.ubatch_size for request in spy.sized} == {ubatch}

    def test_the_split_context_fit_sizes_the_chat_micro_batch(
        self, spy: SpyEngine, model_file: Path
    ) -> None:
        budget = 1024 * BYTES_PER_CTX
        fleet_ctx.fit_split_ctx(
            model_file,
            engine=spy,
            meta=dict(SPY_META),
            slots=1,
            ratio=(1, 1),
            per_device_budget_bytes=[budget, budget],
            gpu_layers=-1,
            flash_attn=False,
            kv_cache_type=cfg.kv_cache_type,
            ctx_ceiling=4096,
            expert_offload=(),
            mtp_layers=0,
        )
        assert {request.ubatch_size for request in spy.sized} == {1024}

    def test_the_split_context_fit_names_chat(self, spy: SpyEngine, model_file: Path) -> None:
        budget = 1024 * BYTES_PER_CTX
        fleet_ctx.fit_split_ctx(
            model_file,
            engine=spy,
            meta=dict(SPY_META),
            slots=1,
            ratio=(1, 1),
            per_device_budget_bytes=[budget, budget],
            gpu_layers=-1,
            flash_attn=False,
            kv_cache_type=cfg.kv_cache_type,
            ctx_ceiling=4096,
            expert_offload=(),
            mtp_layers=0,
        )
        assert {request.role for request in spy.sized} == {WorkerRole.CHAT}


class MtpSpy(SpyEngine):
    """A spy whose model file carries two MTP layers and whose build takes the MTP type."""

    spec_values = LLAMA_SPEC_VALUES

    def model_meta(self, path: Path) -> dict[str, str] | None:
        return {**super().model_meta(path), "nextn_predict_layers": "2"}


@pytest.fixture
def mtp_spy(spy: SpyEngine) -> MtpSpy:
    return MtpSpy(spy.binary())


def _charged(role: WorkerRole) -> int:
    """The MTP layers an estimate of *role* carries: the chat launch drafts with them."""
    return 2 if role is WorkerRole.CHAT else 0


class TestEveryEstimateChargesTheMtpLayers:
    """Each planner site that sizes a chat instance hands the estimate the layers it drafts with."""

    @pytest.mark.parametrize("role", [WorkerRole.CHAT, WorkerRole.EMBED, WorkerRole.RERANK])
    def test_the_slot_fit(self, mtp_spy: MtpSpy, model_file: Path, role: WorkerRole) -> None:
        planning._fit_slots(
            4,
            role,
            model_file,
            100,
            mmproj_path=None,
            unified=False,
            budget=1 << 40,
            engine=mtp_spy,
        )
        assert {request.mtp_layers for request in mtp_spy.sized} == {_charged(role)}

    def test_the_chat_host_estimate(self, mtp_spy: MtpSpy, model_file: Path) -> None:
        planning._chat_host_estimate(model_file, 100, 2, mtp_spy)
        assert {request.mtp_layers for request in mtp_spy.sized} == {2}

    @pytest.mark.parametrize("role", [WorkerRole.CHAT, WorkerRole.EMBED, WorkerRole.RERANK])
    def test_the_placement_estimate(self, mtp_spy: MtpSpy, role: WorkerRole) -> None:
        planning._estimate_role(role, "ref", engine=mtp_spy, slots=1)
        assert mtp_spy.sized[-1].mtp_layers == _charged(role)

    @pytest.mark.parametrize("role", [WorkerRole.CHAT, WorkerRole.EMBED, WorkerRole.RERANK])
    def test_the_split_peak(self, mtp_spy: MtpSpy, role: WorkerRole) -> None:
        planning._peak_estimator({role: "ref"}, engines_for_all_roles(mtp_spy))(role, (1, 1), ())
        assert mtp_spy.sized[-1].mtp_layers == _charged(role)

    @pytest.mark.parametrize("role", [WorkerRole.CHAT, WorkerRole.EMBED, WorkerRole.RERANK])
    def test_every_estimate_of_a_launch(self, mtp_spy: MtpSpy, role: WorkerRole) -> None:
        plan = InstancePlan(role=role, devices=(SPY_DEVICE.index,))
        planning._launch_for(plan, "ref", {SPY_DEVICE.index: SPY_DEVICE}, engine=mtp_spy)
        assert len(mtp_spy.sized) >= 2
        assert {request.mtp_layers for request in mtp_spy.sized} == {_charged(role)}

    def test_the_chat_window_fit(self, mtp_spy: MtpSpy, model_file: Path) -> None:
        planning.fit_chat_ctx(
            model_file, dict(SPY_META), available_bytes=1 << 40, ctx_ceiling=4096, engine=mtp_spy
        )
        assert {request.mtp_layers for request in mtp_spy.sized} == {2}

    def test_the_split_window_fit(self, mtp_spy: MtpSpy) -> None:
        fitter, _target = planning._chat_split_ctx_objective(
            {WorkerRole.CHAT: "chat-ref"}, engines_for_all_roles(mtp_spy)
        )
        assert fitter is not None
        budget = 1024 * BYTES_PER_CTX
        fitter((1, 1), [budget, budget])
        assert mtp_spy.sized
        assert {request.mtp_layers for request in mtp_spy.sized} == {2}

    def test_a_plain_spy_charges_none_for_the_same_file(self, spy: SpyEngine) -> None:
        plan = InstancePlan(role=WorkerRole.CHAT, devices=(SPY_DEVICE.index,))
        planning._launch_for(plan, "ref", {SPY_DEVICE.index: SPY_DEVICE}, engine=spy)
        assert {request.mtp_layers for request in spy.sized} == {0}


class TestModelMeta:
    def test_expert_offload_follows_the_engine_metadata(
        self, spy: SpyEngine, model_file: Path
    ) -> None:
        assert planning._role_expert_offload(model_file, engine=spy)
        assert spy.meta_paths == [model_file]

    def test_ref_is_moe_follows_the_engine_metadata(self, spy: SpyEngine) -> None:
        assert planning._ref_is_moe("any-ref", engine=spy) is True

    def test_embed_token_cap_follows_the_engine_window(
        self, spy: SpyEngine, model_file: Path, monkeypatch
    ) -> None:
        # A chunk window above the fallback context, so the header's context decides it.
        monkeypatch.setattr(cfg, "chunk_size", 3000)
        cap = planning.planned_embed_token_cap("embed-ref", engine=spy)
        unread = engine_params.embed_token_cap(
            planning.apply_ctx_downshift(
                WorkerRole.EMBED, planning._aux_role_ctx(WorkerRole.EMBED, model_file, None)
            )
        )
        expected = engine_params.embed_token_cap(
            planning.apply_ctx_downshift(
                WorkerRole.EMBED,
                planning._aux_role_ctx(WorkerRole.EMBED, model_file, dict(SPY_META)),
            )
        )
        assert cap == expected
        assert cap != unread

    def test_fallback_floor_reads_the_engine_metadata(
        self, spy: SpyEngine, model_file: Path
    ) -> None:
        floor = planning._fallback_floor_for(WorkerRole.CHAT, "chat-ref", 1 << 30, engine=spy)
        by_hand = planning._analytic_footprint_floor(
            1 << 30,
            role=WorkerRole.CHAT,
            meta=dict(SPY_META),
            ctx=planning._placement_estimate_ctx(
                WorkerRole.CHAT, model_file, dict(SPY_META), engine=spy
            ),
            slots=planning._placement_estimate_slots(
                WorkerRole.CHAT,
                dict(SPY_META),
                model_path=model_file,
                ctx=0,
                mmproj_path=None,
                engine=spy,
            ),
            engine=spy,
        )
        assert spy.meta_paths == [model_file]
        assert floor == by_hand


class TestEngineCapabilities:
    def test_fit_target_follows_the_engine(self, spy: SpyEngine) -> None:
        card = (SPY_DEVICE,)
        assert planning._chat_fit_target_mib(spy.binary(), card, {}, engine=spy)
        assert not planning._chat_fit_target_mib(
            spy.binary(), card, {}, engine=_NoFitSpy(spy._binary)
        )

    @pytest.mark.parametrize("usable", [0.5, 0.89, 0.9, 0.95, 1.0])
    @pytest.mark.parametrize("card_gib", [8, 24])
    def test_placement_charges_a_spilled_chat_what_the_launch_fit_target_leaves_it(
        self, spy: SpyEngine, monkeypatch: pytest.MonkeyPatch, usable: float, card_gib: int
    ) -> None:
        monkeypatch.setattr(cfg, "usable_vram_fraction", usable)
        card = card_gib << 30
        device = dataclasses.replace(SPY_DEVICE, total_bytes=card, free_bytes=card)

        (target,) = planning._chat_fit_target_mib(spy.binary(), (device,), {}, engine=spy)
        plan = placement.plan_placement(
            [placement.ModelPlacementInput(WorkerRole.CHAT, 100 << 30, engine_fits=True)],
            [(0, card)],
            estimate_peak=lambda *_a: (100 << 30,),
        )

        charged = (100 << 30) - plan.tight_roles[WorkerRole.CHAT]
        assert charged == pytest.approx(card - target * (1 << 20), abs=1 << 20)

    def test_the_launch_fit_target_adds_the_reserve_in_whole_mib(self, spy: SpyEngine) -> None:
        reserved = {SPY_DEVICE.index: (2 << 30) + 1}

        target = planning._chat_fit_target_mib(spy.binary(), (SPY_DEVICE,), reserved, engine=spy)

        assert target == (1024 + 2048 + 1,)

    def test_chat_offload_fit_follows_the_engine(
        self, spy: SpyEngine, model_file: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(cfg, "cpu_moe", False)
        monkeypatch.setattr(
            planning, "_role_gpu_layers", lambda role: engine_params.N_GPU_LAYERS_AUTO
        )
        assert planning._engine_fits_chat_offload(model_file, spy.binary(), spy) is True
        assert (
            planning._engine_fits_chat_offload(model_file, spy.binary(), _NoFitSpy(spy._binary))
            is False
        )

    def test_shared_kv_follows_the_engine(self, spy: SpyEngine) -> None:
        assert planning._engine_shares_kv(spy.binary(), engine=spy) is True
        assert planning._engine_shares_kv(spy.binary(), engine=_NoFitSpy(spy._binary)) is False


class _NoFitSpy(SpyEngine):
    """A spy that reports none of the optional capabilities."""

    def supports_fit_target(self, binary: Path) -> bool:
        return False

    def supports_shared_kv(self, binary: Path) -> bool:
        return False

    def check_readback(self, binary: Path) -> bool:
        return False


class _FitOfItsOwnBinarySpy(SpyEngine):
    """A spy that supports a fit target for its own binary and for no other path."""

    def supports_fit_target(self, binary: Path) -> bool:
        return binary == self._binary


_SPY_CARDS = {SPY_DEVICE.index: SPY_DEVICE}


class TestLaunchBuild:
    @pytest.mark.parametrize("role", [WorkerRole.CHAT, WorkerRole.EMBED])
    def test_launch_is_built_from_the_engine_answers(
        self, spy: SpyEngine, model_file: Path, role: WorkerRole, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(cfg, "cpu_moe", True)
        launch = planning.build_single_role_launch(role, model_file, engine=spy)
        argv = launch.argv
        assert argv[0] == str(spy.binary())  # binary()
        assert "--chat-mode" in argv  # role_spec(): the fake spec adds its flag
        assert "--spy-readback=True" in argv  # check_readback()
        assert "--spy-moe=True" in argv  # model_meta(): the experts in its header
        assert launch.env_overrides["SPY_RUNTIME"] == "1"  # runtime_env()
        assert spy.env_binaries == [spy.binary()]  # runtime_env() gets the launch binary
        assert launch.swap_extras == SPY_EXTRAS  # swap_extras()
        assert spy.meta_paths and set(spy.meta_paths) == {model_file}

    def test_chat_launch_asks_the_engine_for_fit_and_shared_kv(
        self, spy: SpyEngine, model_file: Path
    ) -> None:
        launch = planning.build_single_role_launch(WorkerRole.CHAT, model_file, engine=spy)
        assert any(a.startswith("--spy-fit=(") and a != "--spy-fit=()" for a in launch.argv)
        assert f"--spy-kv={launch.ctx}" in launch.argv

    def test_a_launch_for_a_role_other_than_chat_leaves_no_fit_target(self, spy: SpyEngine) -> None:
        plan = InstancePlan(role=WorkerRole.EMBED, devices=(SPY_DEVICE.index,))
        launch = planning._launch_for(plan, "org/repo/embed.gguf", _SPY_CARDS, engine=spy)
        assert "--spy-fit=()" in launch.argv

    def test_the_chat_fit_target_is_asked_about_the_engine_binary(self, spy: SpyEngine) -> None:
        plan = InstancePlan(role=WorkerRole.CHAT, devices=(SPY_DEVICE.index,))
        launch = planning._launch_for(
            plan, "org/repo/chat.gguf", _SPY_CARDS, engine=_FitOfItsOwnBinarySpy(spy._binary)
        )
        assert any(a.startswith("--spy-fit=(") and a != "--spy-fit=()" for a in launch.argv)

    def test_the_launch_needs_the_engine_binary(self, spy: SpyEngine, model_file: Path) -> None:
        with pytest.raises(ProviderError, match="spy binary missing"):
            planning.build_single_role_launch(WorkerRole.CHAT, model_file, engine=_binaryless(spy))


class TestProvider:
    def test_unusable_reason_of_a_bundled_engine_names_the_installed_server_problem(
        self, spy: SpyEngine, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def missing() -> Path:
            raise ProviderError("pack server missing", kind=ProviderErrorKind.NOT_FOUND)

        monkeypatch.setattr(
            EngineBook,
            "read",
            lambda self: BookReading(engines_for_all_roles(_binaryless(spy)), {}),
        )
        monkeypatch.setattr(provider_module, "installed_llama_server", lambda: spy._binary)
        assert FleetProvider()._engine_problem() is None
        monkeypatch.setattr(provider_module, "installed_llama_server", missing)
        assert str(FleetProvider()._engine_problem()) == "pack server missing"

    def test_unusable_reason_of_an_unbundled_engine_names_its_binary_problem(
        self, spy: SpyEngine, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(type(spy), "bundled", False)
        monkeypatch.setattr(
            EngineBook, "read", lambda self: BookReading(engines_for_all_roles(spy), {})
        )
        assert FleetProvider()._engine_problem() is None
        monkeypatch.setattr(type(_binaryless(spy)), "bundled", False)
        monkeypatch.setattr(
            EngineBook,
            "read",
            lambda self: BookReading(engines_for_all_roles(_binaryless(spy)), {}),
        )
        reason = str(FleetProvider()._engine_problem())
        assert "spy binary missing" in reason

    def test_clients_carry_the_engine_request_profile(
        self, spy: SpyEngine, model_file: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        launch = planning.build_single_role_launch(WorkerRole.EMBED, model_file, engine=spy)
        monkeypatch.setattr(
            EngineBook, "read", lambda self: BookReading(engines_for_all_roles(spy), {})
        )
        provider = FleetProvider()
        swap = SimpleNamespace(
            endpoint=lambda: "http://127.0.0.1:1", api_key=None, log_path=tmp_path / "log"
        )
        with provider._lock:
            provider._adopt_group("embed", swap, [launch])  # type: ignore[arg-type]
        client = provider._clients[WorkerRole.EMBED][0]
        assert client._profile.label == "fake-engine"
        assert client._profile.reasoning_field == "thoughts"

    def test_each_role_client_carries_the_profile_of_its_own_engine(
        self, spy: SpyEngine, model_file: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        chat = planning.build_single_role_launch(WorkerRole.CHAT, model_file, engine=spy)
        embed = planning.build_single_role_launch(WorkerRole.EMBED, model_file, engine=spy)
        monkeypatch.setattr(EngineBook, "read", lambda self: BookReading(_mixed_book(spy), {}))
        provider = FleetProvider()
        swap = SimpleNamespace(
            endpoint=lambda: "http://127.0.0.1:1", api_key=None, log_path=tmp_path / "log"
        )
        with provider._lock:
            provider._adopt_group("chat", swap, [chat])  # type: ignore[arg-type]
            provider._adopt_group("embed", swap, [embed])  # type: ignore[arg-type]
        chat_profile = provider._clients[WorkerRole.CHAT][0]._profile
        embed_profile = provider._clients[WorkerRole.EMBED][0]._profile
        assert chat_profile.label == "fake-engine"
        assert embed_profile.label == LLAMA.request_profile(WorkerRole.EMBED).label
        assert chat_profile.label != embed_profile.label

    def test_a_chat_client_carries_the_served_window_and_an_embed_client_none(
        self, spy: SpyEngine, model_file: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        chat = planning.build_single_role_launch(WorkerRole.CHAT, model_file, engine=spy)
        embed = planning.build_single_role_launch(WorkerRole.EMBED, model_file, engine=spy)
        monkeypatch.setattr(EngineBook, "read", lambda self: BookReading(_mixed_book(spy), {}))
        provider = FleetProvider()
        swap = SimpleNamespace(
            endpoint=lambda: "http://127.0.0.1:1", api_key=None, log_path=tmp_path / "log"
        )
        with provider._lock:
            provider._adopt_group("chat", swap, [chat])  # type: ignore[arg-type]
            provider._adopt_group("embed", swap, [embed])  # type: ignore[arg-type]
        assert chat.ctx > 0
        assert provider._clients[WorkerRole.CHAT][0]._chat_ctx == chat.ctx
        assert provider._clients[WorkerRole.EMBED][0]._chat_ctx is None

    def test_adopting_a_role_whose_engine_went_raises_the_engine_text(
        self, spy: SpyEngine, model_file: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        launch = planning.build_single_role_launch(WorkerRole.EMBED, model_file, engine=spy)
        monkeypatch.setattr(cfg, "embedding_model", "mlx-community/Qwen3-Embedding-0.6B-8bit#mlx")
        monkeypatch.setattr(EngineBook, "read", lambda self: BookReading({}, {}))
        provider = FleetProvider()
        swap = SimpleNamespace(
            endpoint=lambda: "http://127.0.0.1:1", api_key=None, log_path=tmp_path / "log"
        )
        with provider._lock, pytest.raises(NoEngineError, match="For embed: "):
            provider._adopt_group("embed", swap, [launch])  # type: ignore[arg-type]
        assert WorkerRole.EMBED not in provider._clients

    def _record_engine_use(
        self, monkeypatch: pytest.MonkeyPatch, spy: SpyEngine, model_file: Path, tmp_path: Path
    ) -> dict[str, list[Any]]:
        """Stand in for the planner and the swap manager; record the engine each one gets."""
        import lilbee.providers.fleet.provider as prov_mod

        seen: dict[str, list[Any]] = {"probe": [], "plan": [], "refresh": [], "swap": []}
        launch = planning.build_single_role_launch(WorkerRole.EMBED, model_file, engine=spy)
        monkeypatch.setattr(EngineBook, "read", lambda self: BookReading(_mixed_book(spy), {}))
        monkeypatch.setattr(planning, "snapshot_engine", lambda *_args: spy)

        class _Swap:
            bound = False
            api_key: str | None = None
            log_path = tmp_path / "log"

            def __init__(self, work_dir: Path, group: object) -> None:
                pass

            def start(self, launches: list[Any], *, engines: Any, **kwargs: object) -> None:
                seen["swap"].append(engines)

            def endpoint(self) -> str:
                return "http://127.0.0.1:1"

            def shutdown(self) -> None:
                return None

            def health_warnings(self) -> list[Any]:
                return []

        monkeypatch.setattr(prov_mod, "SwapManager", _Swap)
        monkeypatch.setattr(prov_mod, "reap_stale", lambda *args, **kwargs: None)
        monkeypatch.setattr(prov_mod, "_engine_lifetime", lambda data_dir: None)
        monkeypatch.setattr(prov_mod, "_warm_ttl_seconds", lambda *args, **kwargs: 0)
        monkeypatch.setattr(
            planning, "capture_plan_probe", lambda engine: seen["probe"].append(engine) or {}
        )
        monkeypatch.setattr(
            planning, "refresh_plan_devices", lambda engine: seen["refresh"].append(engine)
        )

        def _plan(*, engines: Any, roles: Any = None, reading: Any = None) -> planning.FleetPlan:
            seen["plan"].append(engines)
            return planning.FleetPlan((launch,))

        monkeypatch.setattr(planning, "plan_all_launches", _plan)
        return seen

    def test_build_plans_and_spawns_with_the_provider_engine(
        self, spy: SpyEngine, model_file: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        seen = self._record_engine_use(monkeypatch, spy, model_file, tmp_path)
        provider = FleetProvider()
        assert provider._plan_and_spawn(tmp_path)
        assert seen["probe"] == [_mixed_book(spy)]
        assert seen["plan"] == [_mixed_book(spy)]
        assert seen["swap"] == [_mixed_book(spy)]

    def test_reload_replans_and_respawns_with_the_provider_engine(
        self, spy: SpyEngine, model_file: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        seen = self._record_engine_use(monkeypatch, spy, model_file, tmp_path)
        provider = FleetProvider()
        monkeypatch.setattr(provider, "_reload_dir", lambda: tmp_path)
        monkeypatch.setattr(provider, "_preload_restarted", lambda restarted: None)
        provider._reload_pass()
        assert seen["refresh"] == [_mixed_book(spy)]
        assert seen["probe"] == [
            _mixed_book(spy)
        ]  # nothing was running, so the reload re-captures the box
        assert seen["plan"] == [_mixed_book(spy)]
        assert seen["swap"] == [_mixed_book(spy)]

    def _no_engine_provider(
        self, monkeypatch: pytest.MonkeyPatch, spy: SpyEngine, model_file: Path
    ) -> RoutingProvider:
        """The routing provider over a fleet whose chat model no installed engine loads."""
        monkeypatch.setattr(cfg, "chat_model", "org/repo#mlx")
        notice = resolve_engines(cfg).choices[WorkerRole.CHAT].notice or ""
        launch = planning.build_single_role_launch(WorkerRole.EMBED, model_file, engine=spy)
        monkeypatch.setattr(
            EngineBook,
            "read",
            lambda self: BookReading({WorkerRole.EMBED: spy}, {WorkerRole.CHAT: notice}),
        )
        monkeypatch.setattr(
            planning,
            "plan_all_launches",
            lambda *, engines, roles=None, reading=None: planning.FleetPlan(
                (launch,), skipped_no_engine={WorkerRole.CHAT: "org/repo#mlx"}
            ),
        )
        routing = RoutingProvider()
        routing._local = FleetProvider()
        return routing

    def _no_engine_warnings(self, routing: RoutingProvider) -> list[tuple[WarningCode, str]]:
        """Every warning, whatever its code, that speaks of the chat model with no engine."""
        return [
            (w.code, w.message) for w in routing.health_warnings() if "org/repo#mlx" in w.message
        ]

    def test_build_gives_one_warning_for_a_role_with_no_engine(
        self, spy: SpyEngine, model_file: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        self._record_engine_use(monkeypatch, spy, model_file, tmp_path)
        routing = self._no_engine_provider(monkeypatch, spy, model_file)
        assert isinstance(routing._local, FleetProvider)
        assert routing._local._plan_and_spawn(tmp_path)
        warnings = self._no_engine_warnings(routing)
        assert len(warnings) == 1
        code, message = warnings[0]
        assert code is WarningCode.ENGINE_FALLBACK
        assert message.startswith("For chat: No installed engine loads the mlx format")
        assert "mlx loads it." in message

    def test_reload_gives_one_warning_for_a_role_with_no_engine(
        self, spy: SpyEngine, model_file: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        self._record_engine_use(monkeypatch, spy, model_file, tmp_path)
        routing = self._no_engine_provider(monkeypatch, spy, model_file)
        provider = routing._local
        assert isinstance(provider, FleetProvider)
        monkeypatch.setattr(provider, "_reload_dir", lambda: tmp_path)
        monkeypatch.setattr(provider, "_preload_restarted", lambda restarted: None)
        provider._reload_pass()
        warnings = self._no_engine_warnings(routing)
        assert [code for code, _ in warnings] == [WarningCode.ENGINE_FALLBACK]


class TestProviderCallersAskTheRoleEngine:
    """Chat on the host engine and the other roles on a spy: a caller must ask the role's own."""

    @pytest.fixture
    def mixed(self, spy: SpyEngine, monkeypatch: pytest.MonkeyPatch) -> None:
        book = {**engines_for_all_roles(spy), WorkerRole.CHAT: LLAMA}
        monkeypatch.setattr(EngineBook, "read", lambda self: BookReading(book, {}))
        monkeypatch.setattr(planning, "snapshot_engine", lambda engines: LLAMA)

    def test_supports_rerank_asks_the_rerank_engine(
        self, spy: SpyEngine, mixed: None, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(type(spy), "served_roles", frozenset({WorkerRole.EMBED}))
        assert WorkerRole.RERANK in LLAMA.served_roles
        assert FleetProvider().supports_rerank() is False

    def test_supports_rerank_is_false_when_no_engine_holds_the_rerank_role(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        book = {WorkerRole.CHAT: LLAMA}
        monkeypatch.setattr(EngineBook, "read", lambda self: BookReading(book, {}))
        assert FleetProvider().supports_rerank() is False

    def test_a_rerank_call_is_served_by_the_rerank_roles_engine(
        self,
        spy: SpyEngine,
        mixed: None,
        model_file: Path,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A rerank request reaches the rerank role's client, not the chat role's."""
        chat = planning.build_single_role_launch(WorkerRole.CHAT, model_file, engine=spy)
        rerank = planning.build_single_role_launch(WorkerRole.RERANK, model_file, engine=spy)
        provider = FleetProvider()
        swap = SimpleNamespace(
            endpoint=lambda: "http://127.0.0.1:1",
            api_key=None,
            log_path=tmp_path / "log",
            running=True,
        )
        with provider._lock:
            provider._adopt_group("chat", swap, [chat])  # type: ignore[arg-type]
            provider._adopt_group("rerank", swap, [rerank])  # type: ignore[arg-type]
        chat_client = provider._clients[WorkerRole.CHAT][0]
        rerank_client = provider._clients[WorkerRole.RERANK][0]
        assert chat_client._profile.label == LLAMA.request_profile(WorkerRole.CHAT).label
        assert rerank_client._profile.label == spy.request_profile(WorkerRole.RERANK).label
        asked: list[str] = []
        monkeypatch.setattr(
            chat_client, "rerank", lambda q, c: asked.append("chat") or [0.0] * len(c)
        )
        monkeypatch.setattr(
            rerank_client, "rerank", lambda q, c: asked.append("rerank") or [0.5] * len(c)
        )
        assert provider.rerank("q", ["a", "b"]) == [0.5, 0.5]
        assert asked == ["rerank"]

    def test_embed_token_cap_reads_the_model_with_the_embed_engine(
        self, spy: SpyEngine, mixed: None, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(cfg, "embedding_model", "org/repo/embed.gguf")
        FleetProvider().embed_token_cap()
        assert spy.meta_paths

    def test_embed_token_cap_is_none_when_the_embed_role_has_no_engine(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        book = {WorkerRole.CHAT: LLAMA}
        monkeypatch.setattr(EngineBook, "read", lambda self: BookReading(book, {}))
        assert FleetProvider().embed_token_cap() is None

    def test_the_placeable_check_asks_each_role_engine_and_the_total_asks_the_host(
        self, spy: SpyEngine, mixed: None, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import lilbee.providers.fleet.provider as prov_mod

        asked: dict[WorkerRole, Any] = {}
        totals: list[Any] = []

        def _placeable(role: WorkerRole, model: str, total: int, *, engine: Any) -> bool:
            asked[role] = engine
            return True

        plan = SimpleNamespace(
            launches=[
                SimpleNamespace(role=role, settings={})
                for role in (WorkerRole.CHAT, WorkerRole.EMBED)
            ],
            skipped_not_installed={},
            refused_roles={},
        )
        monkeypatch.setattr(planning, "plan_all_launches", lambda **_k: plan)
        monkeypatch.setattr(planning, "role_model_placeable", _placeable)
        monkeypatch.setattr(
            planning, "placeable_total_vram", lambda engine: totals.append(engine) or 1
        )
        monkeypatch.setattr(prov_mod, "_configured_model_for", lambda role: "ref")
        monkeypatch.setattr(prov_mod, "_demanded_chat_ctx", lambda launches, pairs: 0)
        monkeypatch.setattr(prov_mod, "_demanded_vision_slots", lambda pairs: 0)
        prov_mod._placeable_demand(
            LLAMA, {**engines_for_all_roles(spy), WorkerRole.CHAT: LLAMA}, list(WorkerRole)
        )
        assert asked == {WorkerRole.CHAT: LLAMA, WorkerRole.EMBED: spy}
        assert totals == [LLAMA]

    @pytest.mark.parametrize("role", list(WorkerRole), ids=lambda role: role.value)
    def test_a_placed_role_that_is_not_placeable_is_refused_with_a_message(
        self,
        role: WorkerRole,
        spy: SpyEngine,
        mixed: None,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        import lilbee.providers.fleet.provider as prov_mod

        plan = SimpleNamespace(
            launches=[SimpleNamespace(role=role, settings={})],
            skipped_not_installed={},
            refused_roles={},
        )
        monkeypatch.setattr(planning, "plan_all_launches", lambda **_k: plan)
        monkeypatch.setattr(planning, "role_model_placeable", lambda *_a, **_k: False)
        monkeypatch.setattr(planning, "placeable_total_vram", lambda engine: 1)
        monkeypatch.setattr(prov_mod, "_configured_model_for", lambda _role: "org/model")
        with caplog.at_level("WARNING"):
            demand = prov_mod._placeable_demand(LLAMA, engines_for_all_roles(spy), list(WorkerRole))
        assert demand.pairs == set()
        assert list(demand.refused_roles) == [role]
        assert role.value in demand.refused_roles[role]
        assert "org/model" in demand.refused_roles[role]
        assert demand.refused_roles[role] in caplog.messages


class TestSelfCheck:
    def test_the_self_check_client_carries_the_engine_request_profile(
        self, spy: SpyEngine, model_file: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import lilbee.providers.fleet.engines.choice as choice
        import lilbee.providers.fleet.swap_manager as swap_manager
        from lilbee.cli.commands import setup as setup_cmd

        class _Swap:
            api_key = "self-check-key"

            def __init__(self, work_dir: Path, group: object) -> None:
                self.engines: Any = None

            def start(self, launches: list[Any], *, engines: Any) -> None:
                self.engines = engines

            def endpoint(self) -> str:
                return "http://127.0.0.1:1"

        monkeypatch.setattr(spy, "formats", frozenset({"gguf"}))
        monkeypatch.setitem(choice.ADAPTERS, EngineName.LLAMA, spy)  # type: ignore[arg-type]
        monkeypatch.setattr(swap_manager, "SwapManager", _Swap)
        swap, client, work_dir = setup_cmd._self_check_server(WorkerRole.CHAT, model_file)
        try:
            assert swap.engines[WorkerRole.CHAT] is spy
            assert client._profile.label == "fake-engine"
            assert client._profile.reasoning_field == "thoughts"
            assert client._api_key == "self-check-key"
        finally:
            work_dir.rmdir()


class TestClientWording:
    @pytest.fixture
    def client(self, spy: SpyEngine) -> LlamaServerClient:
        profile = dataclasses.replace(
            spy.request_profile(WorkerRole.CHAT),
            label="spy-server",
            context_overflow=re.compile("SPY_CTX_FULL"),
            batch_overflow=re.compile("SPY_BATCH_FULL"),
        )
        return LlamaServerClient("http://127.0.0.1:1", "m", profile=profile)

    @staticmethod
    def _raise(client: LlamaServerClient, code: int, body: str) -> ProviderError:
        response = httpx.Response(code, text=body, request=httpx.Request("POST", "http://x/"))
        with pytest.raises(ProviderError) as caught:
            client._raise_for_status(response)
        return caught.value

    def test_overflow_is_recognised_by_the_engine_pattern(self, client: LlamaServerClient) -> None:
        error = self._raise(client, 400, "SPY_CTX_FULL")
        assert error.kind is ProviderErrorKind.CONTEXT_OVERFLOW

    def test_the_llama_overflow_body_is_not_an_overflow(self, client: LlamaServerClient) -> None:
        overflow = self._raise(client, 400, "SPY_CTX_FULL")
        llama_body = self._raise(client, 400, "exceed_context_size")
        assert llama_body.kind is not overflow.kind

    def test_the_message_names_the_engine_server(self, client: LlamaServerClient) -> None:
        error = self._raise(client, 500, "boom")
        assert str(error).startswith("spy-server returned HTTP 500")
        assert "llama-server" not in str(error)


class _PlannedSpy(SpyEngine):
    """A spy that answers to the name of a shipped engine, so a launch record can name it."""

    name = EngineName.MISTRAL.value


class TestAdoptionUsesTheEngineOfTheLaunch:
    """A launch records the engine it was planned with; adoption reads that record."""

    @pytest.fixture
    def book_reads(self, monkeypatch: pytest.MonkeyPatch) -> list[str]:
        """Every lookup of the installed engines; the book it answers holds llama.cpp only."""
        import lilbee.app.engine_choice as engine_choice

        reads: list[str] = []
        real = engine_choice.installed_engines

        def counted() -> Any:
            reads.append("installed_engines")
            return real()

        monkeypatch.setattr(engine_choice, "installed_engines", counted)

        def read(self: EngineBook) -> BookReading:
            reads.append("read")
            return BookReading(_llama_book(), {})

        monkeypatch.setattr(EngineBook, "read", read)
        return reads

    @pytest.fixture
    def planned(self, spy: SpyEngine, monkeypatch: pytest.MonkeyPatch) -> _PlannedSpy:
        engine = _PlannedSpy(spy.binary())
        monkeypatch.setitem(ADAPTERS, EngineName.MISTRAL, engine)  # type: ignore[arg-type]
        return engine

    def _adopt(
        self, role: WorkerRole, launch: Any, tmp_path: Path, provider: FleetProvider | None = None
    ) -> FleetProvider:
        provider = provider or FleetProvider()
        swap = SimpleNamespace(
            endpoint=lambda: "http://127.0.0.1:1", api_key=None, log_path=tmp_path / "log"
        )
        with provider._lock:
            provider._adopt_group(role.value, swap, [launch])  # type: ignore[arg-type]
        return provider

    def test_a_launch_records_the_engine_it_was_planned_with(
        self, planned: _PlannedSpy, model_file: Path
    ) -> None:
        launch = planning.build_single_role_launch(WorkerRole.EMBED, model_file, engine=planned)

        assert launch.engine == "mistral.rs"

    def test_the_record_keeps_the_engine_on_the_state_file(
        self, planned: _PlannedSpy, model_file: Path
    ) -> None:
        launch = planning.build_single_role_launch(WorkerRole.EMBED, model_file, engine=planned)

        assert InstanceLaunch.from_state(launch.to_state()).engine == "mistral.rs"

    @pytest.mark.parametrize("role", [WorkerRole.CHAT, WorkerRole.EMBED])
    def test_adoption_does_not_look_the_engine_up(
        self,
        planned: _PlannedSpy,
        model_file: Path,
        tmp_path: Path,
        book_reads: list[str],
        role: WorkerRole,
    ) -> None:
        launch = planning.build_single_role_launch(role, model_file, engine=planned)

        provider = self._adopt(role, launch, tmp_path)

        assert book_reads == []
        assert provider._clients[role][0]._profile.label == "fake-engine"

    @pytest.mark.parametrize("role", [WorkerRole.CHAT, WorkerRole.EMBED])
    def test_adoption_keeps_the_engine_of_the_launch_when_the_installs_changed(
        self,
        planned: _PlannedSpy,
        model_file: Path,
        tmp_path: Path,
        book_reads: list[str],
        role: WorkerRole,
    ) -> None:
        launch = planning.build_single_role_launch(role, model_file, engine=planned)

        provider = self._adopt(role, launch, tmp_path)

        # The book now answers llama.cpp for every role; the launch was planned on mistral.rs.
        assert provider._clients[role][0]._profile.label != LLAMA.request_profile(role).label

    def test_adoption_keeps_the_engine_of_the_launch_when_the_book_has_no_engine(
        self,
        planned: _PlannedSpy,
        model_file: Path,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        launch = planning.build_single_role_launch(WorkerRole.EMBED, model_file, engine=planned)
        monkeypatch.setattr(EngineBook, "read", lambda self: BookReading({}, {}))

        provider = self._adopt(WorkerRole.EMBED, launch, tmp_path)

        assert provider._clients[WorkerRole.EMBED][0]._profile.label == "fake-engine"

    def test_a_record_with_no_engine_is_looked_up_once(
        self, planned: _PlannedSpy, model_file: Path, tmp_path: Path, book_reads: list[str]
    ) -> None:
        launch = planning.build_single_role_launch(WorkerRole.EMBED, model_file, engine=planned)
        older = InstanceLaunch.from_state(
            {key: value for key, value in launch.to_state().items() if key != "engine"}
        )
        assert older.engine == ""

        provider = self._adopt(WorkerRole.EMBED, older, tmp_path)

        assert book_reads == ["read"]
        profile = provider._clients[WorkerRole.EMBED][0]._profile
        assert profile.label == LLAMA.request_profile(WorkerRole.EMBED).label

    def test_a_record_of_an_unknown_engine_is_looked_up_once(
        self, planned: _PlannedSpy, model_file: Path, tmp_path: Path, book_reads: list[str]
    ) -> None:
        launch = planning.build_single_role_launch(WorkerRole.EMBED, model_file, engine=planned)
        launch = dataclasses.replace(launch, engine="an-engine-of-a-later-build")

        self._adopt(WorkerRole.EMBED, launch, tmp_path)

        assert book_reads == ["read"]

    def test_binding_to_a_running_engine_names_the_recorded_engine_without_a_lookup(
        self, planned: _PlannedSpy, model_file: Path
    ) -> None:
        from lilbee.providers.fleet.provider import _adopted_engines as adopted_engines

        recorded = planning.build_single_role_launch(WorkerRole.EMBED, model_file, engine=planned)
        older = InstanceLaunch.from_state(
            {key: value for key, value in recorded.to_state().items() if key != "engine"}
        )

        asked: list[str] = []

        def book() -> dict[WorkerRole, Any]:
            asked.append("book")
            return _llama_book()

        assert adopted_engines([recorded], book) == {WorkerRole.EMBED: planned}
        assert asked == []
        assert adopted_engines([older], book) == {WorkerRole.EMBED: LLAMA}
        assert asked == ["book"]

    def test_binding_logs_the_recorded_engine_without_a_lookup(
        self,
        planned: _PlannedSpy,
        model_file: Path,
        tmp_path: Path,
        book_reads: list[str],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        import lilbee.providers.fleet.provider as provider_module

        launch = planning.build_single_role_launch(WorkerRole.EMBED, model_file, engine=planned)
        pair = (launch.role, launch.model)
        monkeypatch.setattr(
            provider_module, "_bindable_group", lambda state, pin, demand: (state, [launch], {pair})
        )

        class _BoundSwap:
            api_key: str | None = None

            def __init__(self, engine_dir: Path, group: str) -> None:
                self.log_path = tmp_path / "log"

            def bind(self, state: object) -> bool:
                return True

            def endpoint(self) -> str:
                return "http://127.0.0.1:1"

        monkeypatch.setattr(provider_module, "SwapManager", _BoundSwap)
        logged: list[tuple[object, int | None]] = []
        monkeypatch.setattr(
            planning,
            "log_engine_launch",
            lambda launch, *, engine, owner_pid=None: logged.append((engine, owner_pid)),
        )
        demand = provider_module._EngineDemand({pair}, 0, {}, {})

        states: Any = {"embed": SimpleNamespace(pid=4321)}

        bound = FleetProvider()._bind_all_in_dir(tmp_path, states, "pin", demand)

        assert bound
        assert book_reads == []
        assert logged == [(planned, 4321)]


def _llama_book() -> dict[WorkerRole, Any]:
    return engines_for_all_roles(LLAMA)  # type: ignore[return-value]


def test_the_spy_differs_from_llama_on_every_member(spy: SpyEngine) -> None:
    profile: RequestProfile = spy.request_profile(WorkerRole.CHAT)
    assert profile.label != LLAMA.request_profile(WorkerRole.CHAT).label
    assert spy.runtime_env(Path("/b/server")) != LLAMA.runtime_env(Path("/b/server"))
    assert spy.swap_extras(None) != LLAMA.swap_extras(None)  # type: ignore[arg-type]
    assert not lists(LLAMA, DeclaredArch(gguf="spyarch"), None, session_host())


ON_DISK = DiskTensors(("table",), 3 * 1024**3)


class DiskSpy(SpyEngine):
    """A spy that leaves one table of every model on disk."""

    def __init__(self, binary: Path, on_disk: DiskTensors = ON_DISK) -> None:
        super().__init__(binary)
        self.on_disk = on_disk
        self.listed: list[list[FleetDevice]] = []
        self.launched: list[Any] = []

    def disk_tensors(
        self, model_path: Path, binary: Path, devices: Sequence[FleetDevice]
    ) -> DiskTensors:
        self.listed.append(list(devices))
        return self.on_disk

    def launch_argv(self, spec: Any, request: Any) -> list[str]:
        self.launched.append(request)
        return super().launch_argv(spec, request)


@pytest.fixture
def disk_spy(spy: SpyEngine) -> DiskSpy:
    return DiskSpy(spy.binary())


class TestEveryEstimateLeavesTheDiskTensorsOut:
    """Each planner site that sizes a model names the weights that stay on disk."""

    def _all_named(self, engine: DiskSpy) -> bool:
        return bool(engine.sized) and {r.disk_tensors for r in engine.sized} == {ON_DISK}

    @pytest.mark.parametrize("role", [WorkerRole.CHAT, WorkerRole.EMBED, WorkerRole.RERANK])
    def test_every_estimate_of_a_launch_and_the_launch(
        self, disk_spy: DiskSpy, role: WorkerRole
    ) -> None:
        plan = InstancePlan(role=role, devices=(SPY_DEVICE.index,))
        planning._launch_for(plan, "ref", {SPY_DEVICE.index: SPY_DEVICE}, engine=disk_spy)
        assert self._all_named(disk_spy)
        assert [r.disk_tensors for r in disk_spy.launched] == [ON_DISK]

    @pytest.mark.parametrize("role", [WorkerRole.CHAT, WorkerRole.EMBED])
    def test_the_placement_estimate(self, disk_spy: DiskSpy, role: WorkerRole) -> None:
        planning._estimate_role(role, "ref", engine=disk_spy)
        assert self._all_named(disk_spy)

    def test_the_split_peak_and_the_window_fits(self, disk_spy: DiskSpy, model_file: Path) -> None:
        engines = engines_for_all_roles(disk_spy)
        planning._peak_estimator({WorkerRole.CHAT: "ref"}, engines)(WorkerRole.CHAT, (1, 1), ())
        planning.fit_chat_ctx(
            model_file, dict(SPY_META), available_bytes=1 << 40, ctx_ceiling=4096, engine=disk_spy
        )
        fitter, _target = planning._chat_split_ctx_objective({WorkerRole.CHAT: "ref"}, engines)
        assert fitter is not None
        fitter((1, 1), [1024 * BYTES_PER_CTX] * 2)
        assert self._all_named(disk_spy)

    def test_the_adapter_sees_the_cards_the_engine_lists(
        self, disk_spy: DiskSpy, model_file: Path
    ) -> None:
        planning._disk_tensors(model_file, engine=disk_spy)
        assert disk_spy.listed == [[SPY_DEVICE]]

    def test_an_engine_with_no_binary_reads_nothing_from_disk(
        self, spy: SpyEngine, model_file: Path
    ) -> None:
        assert planning._disk_tensors(model_file, engine=_binaryless(spy)) == NO_DISK_TENSORS

    def test_the_host_estimate_holds_the_bytes_read_from_disk(
        self, disk_spy: DiskSpy, model_file: Path
    ) -> None:
        estimate = planning._chat_host_estimate(model_file, 100, 2, disk_spy)
        assert estimate == 100 * 2 * BYTES_PER_CTX + 7 + ON_DISK.nbytes
        assert self._all_named(disk_spy)


class TestWeightsOnlyChecksUseTheResidentSize:
    """The checks that compare weights with memory leave out what stays on disk."""

    WEIGHTS = 10 * 1024**3
    RESIDENT = WEIGHTS - ON_DISK.nbytes

    @pytest.fixture(autouse=True)
    def _weights(self, spy: SpyEngine, monkeypatch: pytest.MonkeyPatch) -> None:
        # Expert offload lifts the weight bounds these checks are about.
        monkeypatch.setattr(cfg, "cpu_moe", False)
        monkeypatch.setattr(planning, "_role_weights_bytes", lambda *_a: self.WEIGHTS)

    def _input(self, footprint: int) -> ModelPlacementInput:
        return ModelPlacementInput(role=WorkerRole.CHAT, est_vram_bytes=footprint)

    def test_the_resident_size(self, disk_spy: DiskSpy, spy: SpyEngine) -> None:
        role = WorkerRole.CHAT
        assert planning._resident_weights_bytes(role, "ref", engine=disk_spy) == self.RESIDENT
        assert planning._resident_weights_bytes(role, "ref", engine=spy) == self.WEIGHTS

    def test_admission(self, disk_spy: DiskSpy, spy: SpyEngine) -> None:
        def admit(engine: SpyEngine) -> ModelPlacementInput | None:
            return planning._admit_estimate(
                self._input(1),
                WorkerRole.CHAT,
                "ref",
                total_vram=self.RESIDENT,
                ram_bytes=0,
                engine=engine,
            )

        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(planning.model_cache, "total_system_memory", lambda: 1)
            assert admit(disk_spy) is not None
            assert admit(spy) is None

    def test_the_implausible_floor(self, disk_spy: DiskSpy) -> None:
        floored = planning._floor_implausible_estimate(
            self._input(1), WorkerRole.CHAT, "ref", engine=disk_spy
        )
        assert floored.est_vram_bytes == self.RESIDENT

    def test_the_sizing_failure_fallback(self, disk_spy: DiskSpy, spy: SpyEngine) -> None:
        def charge(engine: SpyEngine) -> int:
            fallback = planning._sizing_failure_fallback(
                WorkerRole.EMBED,
                "ref",
                OSError("no parser"),
                device_count=1,
                total_vram=1 << 40,
                engine=engine,
            )
            assert fallback is not None
            return fallback.est_vram_bytes

        assert self.RESIDENT <= charge(disk_spy) < self.WEIGHTS <= charge(spy)

    def test_the_cpu_role_fallback(
        self, disk_spy: DiskSpy, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def _fail(*_a: Any, **_k: Any) -> None:
            raise OSError("no parser")

        monkeypatch.setattr(planning, "_estimate_role", _fail)
        sized = planning._estimate_cpu_role(
            WorkerRole.EMBED, "ref", engine=disk_spy, skipped_not_installed={}
        )
        assert sized is not None
        assert sized.est_ram_bytes == self.RESIDENT

    def test_two_roles_of_one_file_take_the_resident_file_off_once(
        self, spy: SpyEngine, model_file: Path
    ) -> None:
        model_file.write_bytes(b"x" * 100)
        engine = DiskSpy(spy.binary(), DiskTensors(("table",), 60))
        charged = {model_file}
        shared = planning._without_shared_file(self._input(1000), "ref", charged, engine=engine)
        assert shared.est_vram_bytes == 960

    def test_a_resident_part_that_fits_is_placeable(
        self, disk_spy: DiskSpy, spy: SpyEngine, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(planning.model_cache, "total_system_memory", lambda: 1)
        role = WorkerRole.CHAT
        assert planning.role_model_placeable(
            role, "org/repo/model.gguf", self.RESIDENT, engine=disk_spy
        )
        assert not planning.role_model_placeable(
            role, "org/repo/model.gguf", self.RESIDENT, engine=spy
        )

    def test_a_launch_sizes_the_load_on_the_resident_part(
        self, disk_spy: DiskSpy, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        mapped: list[int] = []
        held: list[int] = []
        monkeypatch.setattr(planning, "_weights_bytes", lambda _p: self.WEIGHTS)
        monkeypatch.setattr(planning, "is_network_path", lambda _p: True)
        monkeypatch.setattr(planning, "_chat_no_mmap", lambda size, **_k: bool(mapped.append(size)))

        def _held(*_a: Any, **kwargs: Any) -> tuple[int, int]:
            held.append(kwargs["weights_bytes"])
            return 0, 0

        monkeypatch.setattr(planning, "_held_host_memory", _held)
        plan = InstancePlan(role=WorkerRole.CHAT, devices=(SPY_DEVICE.index,))
        launch = planning._launch_for(plan, "ref", {SPY_DEVICE.index: SPY_DEVICE}, engine=disk_spy)
        assert set(mapped) == {self.RESIDENT}
        assert held == [self.RESIDENT]
        # The load still reads the whole file, so the ready timeout keeps its size.
        assert launch.weights_bytes == self.WEIGHTS

    def test_a_plan_launches_with_the_tensors_and_reports_a_spill(
        self, disk_spy: DiskSpy, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        monkeypatch.setattr(cfg, "cpu_moe", True)
        monkeypatch.setattr(cfg, "chat_model", "org/repo/spy.gguf")
        monkeypatch.setattr(planning, "_role_weights_bytes", lambda *_a: 1 << 45)
        monkeypatch.setattr(planning.model_cache, "total_system_memory", lambda: 1 << 50)
        with caplog.at_level("WARNING"):
            plan = planning.plan_all_launches(engines=engines_for_all_roles(disk_spy))
        assert plan.launches
        assert {r.disk_tensors for r in disk_spy.launched} == {ON_DISK}
        assert "It will run" in caplog.text

    def test_a_model_the_launch_refuses_is_not_told_it_will_run(
        self, disk_spy: DiskSpy, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        monkeypatch.setattr(cfg, "cpu_moe", True)
        monkeypatch.setattr(cfg, "chat_model", "org/repo/spy.gguf")
        monkeypatch.setattr(planning, "_role_weights_bytes", lambda *_a: 1 << 45)
        monkeypatch.setattr(planning.model_cache, "total_system_memory", lambda: 1 << 50)
        monkeypatch.setattr(disk_spy, "model_meta", lambda _p: SPY_META | {"context_length": "256"})
        with caplog.at_level("WARNING"):
            plan = planning.plan_all_launches(engines=engines_for_all_roles(disk_spy))
        assert WorkerRole.CHAT in plan.refused_roles
        assert "so it will not be served" in caplog.text
        assert "It will run" not in caplog.text

    @pytest.mark.parametrize("site", ["admission", "sizing-failure"])
    def test_host_memory_is_judged_on_the_part_that_is_not_on_disk(
        self, disk_spy: DiskSpy, monkeypatch: pytest.MonkeyPatch, site: str
    ) -> None:
        # The resident part fits under the no-mmap limit of this host; the whole file does not.
        total = self.WEIGHTS
        over_total = total + 1
        monkeypatch.setattr(cfg, "cpu_moe", True)
        monkeypatch.setattr(planning, "is_network_path", lambda _p: True)
        monkeypatch.setattr(planning, "total_system_memory", lambda: total)
        monkeypatch.setattr(planning.model_cache, "total_system_memory", lambda: total)
        monkeypatch.setattr(planning, "_plan_free_system_memory", lambda _e: 0)
        monkeypatch.setattr(planning, "_fallback_floor_for", lambda *_a, **_k: over_total)
        if site == "admission":
            result = planning._admit_estimate(
                self._input(1),
                WorkerRole.CHAT,
                "ref",
                total_vram=1 << 40,
                ram_bytes=over_total,
                engine=disk_spy,
            )
        else:
            result = planning._sizing_failure_fallback(
                WorkerRole.CHAT,
                "ref",
                OSError("no parser"),
                device_count=1,
                total_vram=1 << 40,
                engine=disk_spy,
            )
        assert result is None

    def test_a_chat_split_across_two_cards_fits_its_window_without_the_tensors(
        self, disk_spy: DiskSpy, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        second = dataclasses.replace(SPY_DEVICE, index=SPY_DEVICE.index + 1)
        cards = {d.index: d for d in (SPY_DEVICE, second)}
        monkeypatch.setattr(cfg, "num_ctx", None)
        plan = InstancePlan(role=WorkerRole.CHAT, devices=tuple(cards), tensor_split=(1, 1))
        planning._launch_for(plan, "ref", cards, engine=disk_spy)
        assert any(r.tensor_split for r in disk_spy.sized)
        assert {r.disk_tensors for r in disk_spy.sized} == {ON_DISK}

    def test_the_resident_bytes_decide_whether_host_memory_must_hold_them(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        asked: list[int] = []
        monkeypatch.setattr(planning, "is_network_path", lambda _p: True)
        monkeypatch.setattr(planning, "_chat_no_mmap", lambda size, **_k: asked.append(size))
        planning._host_bytes_must_be_resident(WorkerRole.CHAT, "ref", ON_DISK.nbytes)
        assert asked == [self.RESIDENT]

    @pytest.mark.parametrize(
        ("card_bytes", "unified", "runs_on", "warns"),
        [
            (RESIDENT - 1, False, RunsOn.CARDS, True),
            (RESIDENT, False, RunsOn.CARDS, False),
            (RESIDENT - 1, True, RunsOn.CARDS, False),
            (RESIDENT - 1, False, RunsOn.CPU, False),
            (RESIDENT - 1, False, RunsOn.OWN_GPU, False),
        ],
    )
    def test_the_spill_line_follows_a_placement_on_a_discrete_card(
        self,
        disk_spy: DiskSpy,
        caplog: pytest.LogCaptureFixture,
        card_bytes: int,
        unified: bool,
        runs_on: RunsOn,
        warns: bool,
    ) -> None:
        card = dataclasses.replace(SPY_DEVICE, total_bytes=card_bytes, unified=unified)
        instance = SimpleNamespace(role=WorkerRole.CHAT, runs_on=runs_on, devices=(0,))
        placed = SimpleNamespace(instances=(instance,))
        planning._warn_spilled_roles(
            placed,
            {WorkerRole.CHAT},
            {WorkerRole.CHAT: "ref"},
            engines_for_all_roles(disk_spy),
            [card],
        )
        assert ("It will run" in caplog.text) is warns
