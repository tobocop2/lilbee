"""A role names a device target: the parser, the plan, the real adapters and the refusal."""

from __future__ import annotations

import logging
import re
from pathlib import Path
from types import SimpleNamespace

import pytest

from lilbee.catalog import runnable
from lilbee.providers.fleet import adapters, planning, readback
from lilbee.providers.fleet.devices import EngineDllMissingError, FleetDevice
from lilbee.providers.fleet.engines import LaunchRequest
from lilbee.providers.fleet.engines.ik_llama import IK_LLAMA
from lilbee.providers.fleet.engines.llama import LLAMA
from lilbee.providers.fleet.engines.mistral import MISTRAL, MistralAdapter
from lilbee.providers.fleet.engines.tei import TEI, TeiAdapter
from lilbee.providers.fleet.placement import InstancePlan, placement_from_spec
from lilbee.providers.fleet.placement_spec import (
    PlacementError,
    PlacementSpec,
    RolePlacement,
    TargetRefusedError,
)
from lilbee.providers.roles import RoleTarget, RunsOn, WorkerRole

GIB = 1 << 30
LLAMA_HELP = "  --device <dev1,dev2,..>  devices\n  --fit-target N  margin\n"
OLD_HELP = "  --device-draft <dev>  draft devices\n"


def _no_estimate(
    role: WorkerRole, ratio: tuple[int, ...], _cards: tuple[int, ...]
) -> tuple[int, ...]:
    raise AssertionError(f"{role} was sized for a card")


_CPU_EMBED_INSTANCE = InstancePlan(WorkerRole.EMBED, (), (), 0, RoleTarget.CPU, runs_on=RunsOn.CPU)


def _role_draft(plan: InstancePlan, _ref, _by, **_k) -> SimpleNamespace:
    """A plan-loop launch draft that only names its role and keeps no prompts."""
    return SimpleNamespace(
        launch=SimpleNamespace(role=plan.role, slots=1),
        held_bytes=0,
        checkpoint_bytes=0,
        keeps_prompts=False,
        card_fit=planning._CardFit(),
    )


def _build(monkeypatch: pytest.MonkeyPatch, adapter: type, backend: str | None) -> None:
    monkeypatch.setattr(runnable, "session_host", lambda: None)
    picked = SimpleNamespace(backend=backend)
    monkeypatch.setattr(adapter, "pick_build", lambda _self, _host: picked)


def _help(monkeypatch: pytest.MonkeyPatch, text: str) -> None:
    monkeypatch.setattr(adapters, "engine_help", lambda _binary: text)
    monkeypatch.setattr(readback, "engine_help", lambda _binary: text)


def _llama_launch(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, plan: InstancePlan, engine):
    """The launch the planner builds for *plan* on one card, through the real adapter."""
    model = tmp_path / "m.gguf"
    model.write_bytes(b"x" * 1000)
    binary = tmp_path / "server"
    _help(monkeypatch, LLAMA_HELP)
    monkeypatch.setattr(type(engine), "binary", lambda _self: binary)
    monkeypatch.setattr("lilbee.providers.engine_params.resolve_model_path", lambda _r: model)
    monkeypatch.setattr("lilbee.providers.fleet.engines.llama.read_gguf_metadata", lambda _p: {})
    monkeypatch.setattr(planning, "_role_ctx", lambda _r, _p, _m, *_a, engine: 4096)
    monkeypatch.setattr(
        "lilbee.providers.fleet.engines.llama.llama_server_runtime_env", lambda binary: {}
    )
    card = FleetDevice("CUDA", 0, "gpu0", 24 * GIB, 23 * GIB)
    return planning._launch_for(plan, "ref", {0: card}, engine=engine)


def _flag(argv: list[str], flag: str) -> str | None:
    return argv[argv.index(flag) + 1] if flag in argv else None


class TestSpecTargetClosedSet:
    """Row spec_target_closed_set."""

    @pytest.mark.parametrize(
        ("raw", "target", "replicas"),
        [
            ('{"embed": {"target": "cpu"}}', RoleTarget.CPU, 1),
            ('{"embed": {"target": "cpu", "replicas": 2}}', RoleTarget.CPU, 2),
            ('{"embed": {"target": "npu"}}', RoleTarget.NPU, 1),
            ('{"embed": {"target": "auto"}}', RoleTarget.AUTO, 1),
        ],
    )
    def test_a_target_with_no_card_parses_and_round_trips(
        self, raw: str, target: RoleTarget, replicas: int
    ) -> None:
        spec = PlacementSpec.from_json(raw)
        assert spec.roles[WorkerRole.EMBED] == RolePlacement(
            devices=(), replicas=replicas, target=target
        )
        assert PlacementSpec.from_json(spec.to_json()) == spec

    @pytest.mark.parametrize(
        ("entry", "message"),
        [
            (
                '{"target": "tpu"}',
                "embed: unknown target 'tpu'; choose auto, cpu, gpu, npu",
            ),
            (
                '{"target": null}',
                "embed: unknown target None; choose auto, cpu, gpu, npu",
            ),
            (
                '{"target": ["cpu"]}',
                "embed: unknown target ['cpu']; choose auto, cpu, gpu, npu",
            ),
            (
                '{"target": "cpu", "devices": [0]}',
                "embed: the cpu target takes no devices. "
                "Remove devices, or set the devices with no target.",
            ),
            (
                '{"target": "cpu", "devices": []}',
                "embed: the cpu target takes no devices. "
                "Remove devices, or set the devices with no target.",
            ),
            (
                '{"target": "cpu", "tensor_split": [1]}',
                "embed: the cpu target takes no tensor_split. "
                "Remove tensor_split, or set the devices with no target.",
            ),
            (
                '{"target": "npu", "replicas": 2}',
                "embed: the npu target takes no replicas. "
                "Remove replicas, or set the devices with no target.",
            ),
            (
                '{"target": "auto", "devices": [0], "replicas": 2}',
                "embed: the auto target takes no devices or replicas. "
                "Remove devices, replicas, or set the devices with no target.",
            ),
            ('{"target": "cpu", "replicas": 0}', "embed: replicas must be >= 1"),
            ('{"target": "gpu"}', "embed: at least one device is required"),
            ('{"devices": []}', "embed: at least one device is required"),
        ],
    )
    def test_refused_entries_name_the_value(self, entry: str, message: str) -> None:
        with pytest.raises(PlacementError) as caught:
            PlacementSpec.from_json(f'{{"embed": {entry}}}')
        assert str(caught.value) == message


class TestVisionReplicasAgainstDevices:
    @pytest.mark.parametrize("devices", ["[0]", "[0, 1]"], ids=["one-card", "two-cards"])
    def test_vision_replicas_above_one_are_refused_by_value(self, devices: str) -> None:
        raw = '{"vision": {"devices": ' + devices + ', "replicas": 2}}'
        cards = re.escape(devices)
        with pytest.raises(
            PlacementError,
            match=rf"vision: replicas 2 would put 2 servers on card\(s\) {cards}; it runs one",
        ):
            PlacementSpec.from_json(raw)

    def test_vision_one_replica_named_outright_is_accepted(self) -> None:
        spec = PlacementSpec.from_json('{"vision": {"devices": [0], "replicas": 1}}')
        assert spec.roles[WorkerRole.VISION].replicas == 1

    def test_vision_zero_replicas_are_refused_naming_the_role(self) -> None:
        with pytest.raises(PlacementError, match=r"^vision: replicas must be >= 1$"):
            PlacementSpec.from_json('{"vision": {"devices": [0], "replicas": 0}}')

    def test_a_gpu_entry_keeps_its_devices_replicas_and_target(self) -> None:
        spec = PlacementSpec.from_json(
            '{"chat": {"devices": [0, 1], "replicas": 2, "target": "gpu"}}'
        )
        placed = spec.roles[WorkerRole.CHAT]
        assert (placed.devices, placed.replicas, placed.target) == ((0, 1), 2, RoleTarget.GPU)

    def test_vision_one_replica_on_two_cards_is_accepted(self) -> None:
        spec = PlacementSpec.from_json('{"vision": {"devices": [0, 1]}}')
        assert spec.roles[WorkerRole.VISION].replicas == 1

    def test_embed_replicas_above_its_devices_are_accepted(self) -> None:
        spec = PlacementSpec.from_json('{"embed": {"devices": [0], "replicas": 2}}')
        assert spec.roles[WorkerRole.EMBED].replicas == 2

    def test_vision_replicas_on_a_cpu_target_are_accepted(self) -> None:
        spec = PlacementSpec.from_json('{"vision": {"target": "cpu", "replicas": 2}}')
        assert spec.roles[WorkerRole.VISION].replicas == 2


class TestSpecOldFormSamePlan:
    """Row spec_old_form_same_plan: the plans and JSON below were read at the base."""

    @pytest.mark.parametrize(
        ("raw", "stored"),
        [
            ('{"chat": {"devices": [0]}}', '{"chat": {"devices": [0]}}'),
            (
                '{"chat": {"devices": [0, 1], "tensor_split": [1, 2]}, '
                '"embed": {"devices": [1], "replicas": 2}}',
                '{"chat": {"devices": [0, 1], "tensor_split": [1, 2]}, '
                '"embed": {"devices": [1], "replicas": 2}}',
            ),
            (
                '{"chat": {"devices": [0], "target": "gpu"}}',
                '{"chat": {"devices": [0], "target": "gpu"}}',
            ),
        ],
    )
    def test_stored_form_names_a_target_only_when_the_spec_did(self, raw: str, stored: str) -> None:
        assert PlacementSpec.from_json(raw).to_json() == stored

    def test_plan_of_an_old_spec(self) -> None:
        spec = PlacementSpec.from_json(
            '{"chat": {"devices": [0, 1], "tensor_split": [1, 2]}, '
            '"embed": {"devices": [1], "replicas": 2}}'
        )
        plan = placement_from_spec(
            spec,
            (WorkerRole.CHAT, WorkerRole.EMBED),
            {0: 8 * GIB, 1: 8 * GIB},
            estimate_peak=lambda _role, ratio, _cards: tuple(GIB for _ in ratio),
        )
        assert plan.instances == (
            InstancePlan(WorkerRole.CHAT, (0, 1), (1, 2), 0, RoleTarget.GPU),
            InstancePlan(WorkerRole.EMBED, (1,), (), 0, RoleTarget.GPU),
            InstancePlan(WorkerRole.EMBED, (1,), (), 1, RoleTarget.GPU),
        )
        assert plan.unplaceable_roles == ()


class TestPlan:
    def test_cpu_role_leaves_the_card_list_and_is_not_charged(self) -> None:
        spec = PlacementSpec.from_json('{"embed": {"target": "cpu", "replicas": 2}}')
        plan = placement_from_spec(spec, (WorkerRole.EMBED,), {}, estimate_peak=_no_estimate)
        assert plan.instances == (
            InstancePlan(WorkerRole.EMBED, (), (), 0, RoleTarget.CPU),
            InstancePlan(WorkerRole.EMBED, (), (), 1, RoleTarget.CPU),
        )


class TestCpuRoleArgvFromRealAdapter:
    """Row cpu_role_argv_from_real_adapter, through the planner's launch."""

    @pytest.mark.parametrize("engine", [LLAMA, IK_LLAMA], ids=lambda e: e.name.value)
    def test_llama_family_cpu_target(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, engine
    ) -> None:
        plan = InstancePlan(WorkerRole.EMBED, (), target=RoleTarget.CPU)
        launch = _llama_launch(monkeypatch, tmp_path, plan, engine)
        assert _flag(launch.argv, "--device") == "none"
        assert _flag(launch.argv, "--n-gpu-layers") == "0"
        assert "--fit-target" not in launch.argv
        assert "CUDA_VISIBLE_DEVICES" not in launch.env_overrides

    def test_tei_cpu_target_hides_the_cards_in_its_own_env(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        plan = InstancePlan(WorkerRole.EMBED, (), target=RoleTarget.CPU)
        launch = _llama_launch(monkeypatch, tmp_path, plan, TEI)
        assert launch.env_overrides["CUDA_VISIBLE_DEVICES"] == ""

    def test_llama_cpu_chat_drops_the_fit_margin(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        monkeypatch.setattr(planning, "_chat_fit_target_mib", lambda *_a, **_k: (512,))
        plan = InstancePlan(WorkerRole.CHAT, (), target=RoleTarget.CPU)
        launch = _llama_launch(monkeypatch, tmp_path, plan, LLAMA)
        assert "--fit-target" not in launch.argv
        assert _flag(launch.argv, "--n-gpu-layers") == "0"

    @pytest.mark.parametrize("engine", [LLAMA, IK_LLAMA], ids=lambda e: e.name.value)
    def test_a_cpu_request_cannot_zero_the_layers_and_keep_the_card(
        self, tmp_path: Path, engine
    ) -> None:
        """Measured 424 MiB: --n-gpu-layers 0 without --device none still opens the card."""
        request = LaunchRequest(
            binary=tmp_path / "server",
            model_path=tmp_path / "m.gguf",
            devices=(),
            n_gpu_layers=99,
            slots=1,
            ctx_per_slot=4096,
            target=RoleTarget.CPU,
        )
        spec = engine.role_spec(WorkerRole.EMBED, None, None)
        argv = engine.launch_argv(spec, request)
        assert _flag(argv, "--n-gpu-layers") == "0"
        assert _flag(argv, "--device") == "none"

    @pytest.mark.parametrize("names", [(), ("CUDA0",)])
    def test_a_cpu_request_ignores_a_card_name_it_was_handed(self, tmp_path: Path, names) -> None:
        request = LaunchRequest(
            binary=tmp_path / "server",
            model_path=tmp_path / "m.gguf",
            devices=(),
            device_names=names,
            n_gpu_layers=99,
            slots=1,
            ctx_per_slot=4096,
            target=RoleTarget.CPU,
        )
        argv = LLAMA.launch_argv(LLAMA.role_spec(WorkerRole.EMBED, None, None), request)
        assert _flag(argv, "--device") == "none"

    def test_llama_gpu_role_keeps_its_card(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        plan = InstancePlan(WorkerRole.EMBED, (0,))
        launch = _llama_launch(monkeypatch, tmp_path, plan, LLAMA)
        assert _flag(launch.argv, "--device") != "none"
        assert _flag(launch.argv, "--n-gpu-layers") == "-1"
        assert launch.env_overrides["CUDA_VISIBLE_DEVICES"] == "0"

    @pytest.mark.parametrize(
        ("backend", "target", "flags"),
        [
            ("cuda-sm89", RoleTarget.CPU, ["--cpu"]),
            ("cuda-sm89", RoleTarget.GPU, ["--paged-attn", "off"]),
            ("metal", RoleTarget.CPU, ["--cpu"]),
            ("metal", RoleTarget.GPU, ["--paged-attn", "off"]),
            ("cpu", RoleTarget.CPU, ["--cpu"]),
            ("cpu", RoleTarget.GPU, ["--cpu"]),
        ],
    )
    def test_mistral_target_decides_before_the_build(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
        backend: str,
        target: RoleTarget,
        flags: list[str],
    ) -> None:
        _build(monkeypatch, MistralAdapter, backend)
        request = LaunchRequest(
            binary=tmp_path / "tool",
            model_path=tmp_path / "model",
            devices=(),
            n_gpu_layers=99,
            slots=1,
            ctx_per_slot=4096,
            target=target,
        )
        spec = MISTRAL.role_spec(WorkerRole.EMBED, None, None)
        assert MISTRAL.launch_argv(spec, request) == [
            str(tmp_path / "tool"),
            "serve",
            "--host",
            "127.0.0.1",
            "--port",
            "{port}",
            "embedding",
            *flags,
            "-m",
            str(tmp_path / "model"),
        ]

    def test_a_request_with_no_target_runs_on_the_gpu_flags(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        _build(monkeypatch, MistralAdapter, "cuda-sm89")
        request = LaunchRequest(
            binary=tmp_path / "tool",
            model_path=tmp_path / "model",
            devices=(),
            n_gpu_layers=99,
            slots=1,
            ctx_per_slot=4096,
        )
        spec = MISTRAL.role_spec(WorkerRole.EMBED, None, None)
        argv = MISTRAL.launch_argv(spec, request)
        assert _flag(argv, "--paged-attn") == "off"
        assert "--cpu" not in argv


class TestDeviceTargets:
    def test_llama_with_the_device_flag_offers_the_cpu(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        _help(monkeypatch, LLAMA_HELP)
        offered = frozenset({RoleTarget.GPU, RoleTarget.CPU})
        assert LLAMA.device_targets(tmp_path / "server") == offered
        assert IK_LLAMA.device_targets(tmp_path / "server") == offered

    def test_llama_help_naming_only_a_longer_flag_offers_no_cpu(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        _help(monkeypatch, OLD_HELP)
        assert LLAMA.device_targets(tmp_path / "server") == frozenset({RoleTarget.GPU})

    @pytest.mark.parametrize(
        ("adapter", "engine", "backend", "offered"),
        [
            (MistralAdapter, MISTRAL, "cuda-sm89", {RoleTarget.CPU, RoleTarget.GPU}),
            (MistralAdapter, MISTRAL, "metal", {RoleTarget.CPU, RoleTarget.GPU}),
            (MistralAdapter, MISTRAL, "cpu", {RoleTarget.CPU}),
            (MistralAdapter, MISTRAL, None, {RoleTarget.CPU}),
            (TeiAdapter, TEI, "cuda", {RoleTarget.CPU, RoleTarget.GPU}),
            (TeiAdapter, TEI, "cpu", {RoleTarget.CPU}),
        ],
    )
    def test_build_decides(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
        adapter: type,
        engine,
        backend: str | None,
        offered: set[RoleTarget],
    ) -> None:
        _build(monkeypatch, adapter, backend)
        assert engine.device_targets(tmp_path / "tool") == frozenset(offered)


class _NeverAsked:
    """An engine a gpu role must not question about targets."""

    takes_device_names = True
    gpu_vendors = None

    def device_targets(self, binary: Path) -> frozenset[RoleTarget]:
        raise AssertionError("a gpu role asked for device targets")

    def binary(self) -> Path:
        raise AssertionError("a gpu role resolved a binary for the target check")


class _OffersNothing:
    """An engine whose installed build lists no device at all."""

    def device_targets(self, binary: Path) -> frozenset[RoleTarget]:
        return frozenset()

    def binary(self) -> Path:
        return Path("/engines/server")


@pytest.mark.parametrize(
    "entry",
    ['{"target": "cpu"}', '{"devices": [0], "target": "gpu"}', '{"target": "npu"}'],
    ids=["cpu", "gpu", "npu"],
)
def test_an_engine_that_offers_no_device_refuses_a_role_without_advising_one(entry: str) -> None:
    refused = planning._unusable_targets(
        PlacementSpec.from_json(f'{{"embed": {entry}}}'),
        {WorkerRole.EMBED: "ref"},
        {WorkerRole.EMBED: _OffersNothing()},
    )
    assert refused == {
        WorkerRole.EMBED: "embed: this engine's installed build lists no device that it can run "
        "on. Use another engine for this role."
    }


class TestTargetRefusedPlainMessage:
    """Row target_refused_plain_message, through the planner's own resolve."""

    def _resolve(self, raw: str, engine, devices: list[FleetDevice] | None = None):
        return planning._resolve_placement(
            PlacementSpec.from_json(raw),
            [planning.ModelPlacementInput(WorkerRole.EMBED, 0)],
            {WorkerRole.EMBED: "ref"},
            devices or [],
            engines={WorkerRole.EMBED: engine},
            unified_budget=None,
            host_cards=planning.HostCards(devices or []),
        )

    @pytest.mark.parametrize(
        ("target", "message"),
        [
            (
                "cpu",
                "embed: this engine's installed build cannot run on the CPU. "
                "Choose a GPU or install the CPU build.",
            ),
            (
                "npu",
                "embed: this engine's installed build cannot run on an NPU. "
                "Choose a GPU or the CPU.",
            ),
        ],
    )
    def test_refusal_message(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, target: str, message: str
    ) -> None:
        _help(monkeypatch, OLD_HELP)
        monkeypatch.setattr(type(LLAMA), "binary", lambda _self: tmp_path / "server")
        with pytest.raises(PlacementError) as caught:
            self._resolve(f'{{"embed": {{"target": "{target}"}}}}', LLAMA)
        assert str(caught.value) == message

    def test_usable_cpu_target_is_planned_without_the_card(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        _help(monkeypatch, LLAMA_HELP)
        monkeypatch.setattr(type(LLAMA), "binary", lambda _self: tmp_path / "server")
        plan = self._resolve('{"embed": {"target": "cpu"}}', LLAMA)
        assert plan.instances == (_CPU_EMBED_INSTANCE,)

    def test_gpu_role_never_asks_the_engine_about_targets(self) -> None:
        refused = planning._unusable_targets(
            PlacementSpec.from_json('{"embed": {"devices": [0]}}'),
            {WorkerRole.EMBED: "ref"},
            {WorkerRole.EMBED: _NeverAsked()},
        )
        assert refused == {}

    def test_role_with_no_entry_is_left_to_the_entry_check(self) -> None:
        refused = planning._unusable_targets(
            PlacementSpec.from_json('{"chat": {"target": "cpu"}}'),
            {WorkerRole.EMBED: "ref"},
            {WorkerRole.EMBED: _NeverAsked()},
        )
        assert refused == {}

    def test_mixed_many_card_gate_passes_a_cpu_role_and_stops_a_gpu_role(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        _help(monkeypatch, LLAMA_HELP)
        monkeypatch.setattr(type(LLAMA), "binary", lambda _self: tmp_path / "server")
        monkeypatch.setattr(planning, "_roles_without_a_pin", lambda *_a: (WorkerRole.EMBED,))
        cards = [FleetDevice("CUDA", i, f"gpu{i}", 8 * GIB, 8 * GIB) for i in range(2)]
        plan = self._resolve('{"embed": {"target": "cpu"}}', LLAMA, cards)
        assert plan.instances == (_CPU_EMBED_INSTANCE,)
        monkeypatch.setattr(planning, "_peak_estimator", lambda *_a: _no_estimate)
        refusal = (
            "embed: this engine cannot be told which GPU to use. "
            "Set its target to cpu, or use another engine for this role."
        )
        with pytest.raises(TargetRefusedError) as caught:
            self._resolve('{"embed": {"devices": [0], "target": "gpu"}}', LLAMA, cards)
        assert caught.value.reasons == {WorkerRole.EMBED: refusal}
        with pytest.raises(PlacementError) as plain:
            self._resolve('{"embed": {"devices": [0]}}', LLAMA, cards)
        assert not isinstance(plain.value, TargetRefusedError)
        assert str(plain.value) == refusal

    def test_mixed_many_card_gate_leaves_a_role_with_no_entry_to_the_entry_check(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        _help(monkeypatch, LLAMA_HELP)
        monkeypatch.setattr(type(LLAMA), "binary", lambda _self: tmp_path / "server")
        monkeypatch.setattr(planning, "_roles_without_a_pin", lambda *_a: (WorkerRole.EMBED,))
        monkeypatch.setattr(planning, "_peak_estimator", lambda *_a: _no_estimate)
        cards = [FleetDevice("CUDA", i, f"gpu{i}", 8 * GIB, 8 * GIB) for i in range(2)]
        with pytest.raises(TargetRefusedError, match="no entry for it") as caught:
            self._resolve('{"chat": {"target": "cpu"}}', LLAMA, cards)
        assert set(caught.value.reasons) == {WorkerRole.EMBED}


class TestNoFallbackToAuto:
    """A spec that names a target is never replaced by the automatic plan at launch."""

    def _saved(self, raw: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
        _help(monkeypatch, OLD_HELP)
        monkeypatch.setattr(type(LLAMA), "binary", lambda _self: tmp_path / "server")
        return planning._placement_or_auto(
            PlacementSpec.from_json(raw),
            [],
            {WorkerRole.EMBED: "ref"},
            [],
            engines={WorkerRole.EMBED: LLAMA},
            unified_budget=None,
            host_cards=planning.HostCards([]),
            unpinned=lambda: ([], {WorkerRole.EMBED: "ref"}),
        )

    def test_refused_cpu_target_raises(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        with caplog.at_level(logging.WARNING), pytest.raises(PlacementError, match="CPU build"):
            self._saved('{"embed": {"target": "cpu"}}', monkeypatch, tmp_path)
        assert "automatic placement" not in caplog.text

    def test_old_spec_off_the_hardware_still_falls_back(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        with caplog.at_level(logging.WARNING):
            _, applied, why = self._saved('{"embed": {"devices": [3]}}', monkeypatch, tmp_path)
        assert applied is False
        assert why.startswith("embed is pinned to device 3")
        assert "using automatic placement" in caplog.text


class TestNoDevicePinIsOnePath:
    def test_cpu_target_is_pinned_by_the_adapter_with_no_refusal_warning(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        plan = InstancePlan(WorkerRole.EMBED, (), target=RoleTarget.CPU)
        with caplog.at_level(logging.WARNING):
            launch = _llama_launch(monkeypatch, tmp_path, plan, LLAMA)
        assert _flag(launch.argv, "--device") == "none"
        assert "will not plan onto" not in caplog.text

    def test_no_probe_pins_nothing(self) -> None:
        assert planning._no_device_pin(LLAMA) == ()


class TestExplicitGpuOnABuildWithoutOne:
    """A spec that names the gpu target is refused where an old spec keeps its plan."""

    def _resolve(self, raw: str, engine):
        return planning._resolve_placement(
            PlacementSpec.from_json(raw),
            [],
            {WorkerRole.EMBED: "ref"},
            [FleetDevice("CUDA", 0, "gpu0", 24 * GIB, 23 * GIB)],
            engines={WorkerRole.EMBED: engine},
            unified_budget=None,
            host_cards=planning.HostCards([FleetDevice("CUDA", 0, "gpu0", 24 * GIB, 23 * GIB)]),
        )

    @pytest.mark.parametrize(("adapter", "engine"), [(MistralAdapter, MISTRAL), (TeiAdapter, TEI)])
    def test_named_gpu_is_refused_on_a_cpu_build(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, adapter: type, engine
    ) -> None:
        _build(monkeypatch, adapter, "cpu")
        monkeypatch.setattr(type(engine), "binary", lambda _self: tmp_path / "tool")
        monkeypatch.setattr(
            planning, "_peak_estimator", lambda *_a: lambda _r, ratio, _cards: (1,) * len(ratio)
        )
        with pytest.raises(TargetRefusedError) as caught:
            self._resolve('{"embed": {"target": "gpu", "devices": [0]}}', engine)
        assert str(caught.value) == (
            "embed: this engine's installed build cannot run on a GPU. "
            "Choose the CPU or install a GPU build."
        )
        assert caught.value.reasons == {WorkerRole.EMBED: str(caught.value)}

    @pytest.mark.parametrize(("adapter", "engine"), [(MistralAdapter, MISTRAL), (TeiAdapter, TEI)])
    def test_a_spec_with_no_target_key_keeps_its_plan_on_a_cpu_build(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, adapter: type, engine
    ) -> None:
        _build(monkeypatch, adapter, "cpu")
        monkeypatch.setattr(type(engine), "binary", lambda _self: tmp_path / "tool")
        monkeypatch.setattr(
            planning, "_peak_estimator", lambda *_a: lambda _r, ratio, _cards: (1,) * len(ratio)
        )
        plan = self._resolve('{"embed": {"devices": [0]}}', engine)
        assert plan.instances == (InstancePlan(WorkerRole.EMBED, (0,), (), 0, RoleTarget.GPU),)

    def test_named_gpu_is_kept_apart_in_the_parsed_spec(self) -> None:
        named = PlacementSpec.from_json('{"embed": {"target": "gpu", "devices": [0]}}')
        old = PlacementSpec.from_json('{"embed": {"devices": [0]}}')
        assert named.roles[WorkerRole.EMBED].target is RoleTarget.GPU
        assert old.roles[WorkerRole.EMBED].target is None
        assert old.to_json() == '{"embed": {"devices": [0]}}'
        assert PlacementSpec.from_json(named.to_json()) == named

    def test_saved_named_gpu_is_not_replaced_by_the_automatic_plan(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        _build(monkeypatch, TeiAdapter, "cpu")
        monkeypatch.setattr(type(TEI), "binary", lambda _self: tmp_path / "tool")
        monkeypatch.setattr(
            planning, "_peak_estimator", lambda *_a: lambda _r, ratio, _cards: (1,) * len(ratio)
        )
        with caplog.at_level(logging.WARNING), pytest.raises(TargetRefusedError):
            planning._placement_or_auto(
                PlacementSpec.from_json('{"embed": {"target": "gpu", "devices": [0]}}'),
                [],
                {WorkerRole.EMBED: "ref"},
                [FleetDevice("CUDA", 0, "gpu0", 24 * GIB, 23 * GIB)],
                engines={WorkerRole.EMBED: TEI},
                unified_budget=None,
                host_cards=planning.HostCards([FleetDevice("CUDA", 0, "gpu0", 24 * GIB, 23 * GIB)]),
                unpinned=lambda: ([], {WorkerRole.EMBED: "ref"}),
            )
        assert "automatic placement" not in caplog.text


class TestARefusedRoleDoesNotStopTheOthers:
    """Chat keeps running and the refused role reports its refusal."""

    CPU_EMBED = '{"chat": {"devices": [0]}, "embed": {"target": "cpu"}}'

    def _fleet(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, help_text: str):
        from lilbee.core.config import cfg
        from lilbee.providers.fleet.placement import ModelPlacementInput

        _help(monkeypatch, help_text)
        monkeypatch.setattr(type(LLAMA), "binary", lambda _self: tmp_path / "server")
        monkeypatch.setattr(cfg, "placement", self.CPU_EMBED)
        monkeypatch.setattr(
            planning,
            "_server_model_inputs",
            lambda roles, *, engines, **_k: (
                [ModelPlacementInput(role, GIB) for role in (WorkerRole.CHAT, WorkerRole.EMBED)],
                {WorkerRole.CHAT: "chat-ref", WorkerRole.EMBED: "embed-ref"},
                0,
                {},
            ),
        )
        monkeypatch.setattr(planning, "_draft_launch", _role_draft)
        monkeypatch.setattr(planning, "_unusable_chat_ctx_reason", lambda _launch, _devices: None)
        monkeypatch.setattr(
            planning, "_peak_estimator", lambda *_a: lambda _r, ratio, _cards: (1,) * len(ratio)
        )
        card = FleetDevice("CUDA", 0, "gpu0", 24 * GIB, 23 * GIB)
        monkeypatch.setattr(planning, "_plan_devices", lambda _binary, _engine: [card])
        engines = {WorkerRole.CHAT: LLAMA, WorkerRole.EMBED: LLAMA}
        return planning.plan_launches(None, {0: card}, [card], engines=engines)

    def test_chat_launches_and_the_refused_role_reports_why(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        reason = (
            "embed: this engine's installed build cannot run on the CPU. "
            "Choose a GPU or install the CPU build."
        )
        with caplog.at_level(logging.WARNING):
            plan = self._fleet(monkeypatch, tmp_path, OLD_HELP)
        assert [launch.role for launch in plan.launches] == [WorkerRole.CHAT]
        assert plan.refused_roles == {WorkerRole.EMBED: reason}
        assert reason in caplog.messages
        assert "automatic placement" not in caplog.text

    def test_with_a_usable_build_both_launch_and_nothing_is_refused(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        plan = self._fleet(monkeypatch, tmp_path, LLAMA_HELP)
        assert [launch.role for launch in plan.launches] == [WorkerRole.CHAT, WorkerRole.EMBED]
        assert plan.refused_roles == {}


class TestAGoneCardRefusesOnlyItsRole:
    """With a target in the spec, a missing card or a missing entry refuses that role alone."""

    ROLES = (WorkerRole.CHAT, WorkerRole.VISION, WorkerRole.EMBED)

    def _fleet(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, spec: str):
        from lilbee.core.config import cfg
        from lilbee.providers.fleet.placement import ModelPlacementInput

        _help(monkeypatch, LLAMA_HELP)
        monkeypatch.setattr(type(LLAMA), "binary", lambda _self: tmp_path / "server")
        monkeypatch.setattr(cfg, "placement", spec)
        monkeypatch.setattr(
            planning,
            "_server_model_inputs",
            lambda roles, *, engines, **_k: (
                [ModelPlacementInput(role, GIB) for role in self.ROLES],
                {role: f"{role.value}-ref" for role in self.ROLES},
                0,
                {},
            ),
        )
        monkeypatch.setattr(planning, "_draft_launch", _role_draft)
        monkeypatch.setattr(planning, "_unusable_chat_ctx_reason", lambda _launch, _devices: None)
        monkeypatch.setattr(
            planning, "_peak_estimator", lambda *_a: lambda _r, ratio, _cards: (1,) * len(ratio)
        )
        card = FleetDevice("CUDA", 0, "gpu0", 24 * GIB, 23 * GIB)
        monkeypatch.setattr(planning, "_plan_devices", lambda _binary, _engine: [card])
        engines = {role: LLAMA for role in self.ROLES}
        return planning.plan_launches(None, {0: card}, [card], engines=engines)

    @staticmethod
    def _gone(role: str, card: int = 1) -> str:
        return (
            f"{role} is pinned to device {card}, but this machine lists only device 0. "
            f"Set the {role} devices to a card that exists, or set its target to cpu."
        )

    def test_vision_on_the_missing_card_is_refused_and_the_rest_launch(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        spec = '{"chat": {"devices": [0]}, "vision": {"devices": [1]}, "embed": {"target": "cpu"}}'
        with caplog.at_level(logging.WARNING):
            plan = self._fleet(monkeypatch, tmp_path, spec)
        assert sorted(launch.role for launch in plan.launches) == [
            WorkerRole.CHAT,
            WorkerRole.EMBED,
        ]
        assert plan.refused_roles == {WorkerRole.VISION: self._gone("vision")}
        assert self._gone("vision") in caplog.messages
        assert "automatic placement" not in caplog.text

    def test_chat_on_the_missing_card_is_refused_and_the_rest_launch(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        spec = '{"chat": {"devices": [2]}, "vision": {"devices": [0]}, "embed": {"target": "cpu"}}'
        plan = self._fleet(monkeypatch, tmp_path, spec)
        assert sorted(launch.role for launch in plan.launches) == [
            WorkerRole.EMBED,
            WorkerRole.VISION,
        ]
        assert plan.refused_roles == {WorkerRole.CHAT: self._gone("chat", 2)}

    def test_a_refused_target_and_a_gone_card_each_refuse_only_their_role(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        spec = '{"chat": {"devices": [0]}, "vision": {"devices": [1]}, "embed": {"target": "npu"}}'
        plan = self._fleet(monkeypatch, tmp_path, spec)
        assert [launch.role for launch in plan.launches] == [WorkerRole.CHAT]
        assert plan.refused_roles == {
            WorkerRole.VISION: self._gone("vision"),
            WorkerRole.EMBED: (
                "embed: this engine's installed build cannot run on an NPU. "
                "Choose a GPU or the CPU."
            ),
        }

    def test_an_auto_entry_does_not_stop_the_fallback_when_a_pinned_card_is_gone(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        spec = '{"chat": {"devices": [0]}, "vision": {"devices": [1]}, "embed": {"target": "auto"}}'
        plan = self._fleet(monkeypatch, tmp_path, spec)
        assert sorted(launch.role for launch in plan.launches) == sorted(self.ROLES)
        assert plan.refused_roles == {}

    def test_a_spec_with_no_target_still_falls_back_to_automatic_placement(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        spec = '{"chat": {"devices": [0]}, "vision": {"devices": [1]}, "embed": {"devices": [0]}}'
        with caplog.at_level(logging.WARNING):
            plan = self._fleet(monkeypatch, tmp_path, spec)
        assert sorted(launch.role for launch in plan.launches) == sorted(self.ROLES)
        assert plan.refused_roles == {}
        assert "using automatic placement instead" in caplog.text

    @staticmethod
    def _no_entry(role: str) -> str:
        return (
            f"{role} has a model but the placement has no entry for it. "
            f"Add an entry for {role} with devices or a target, or clear the placement."
        )

    def test_a_role_with_no_entry_is_refused_and_the_rest_launch(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        spec = '{"chat": {"devices": [0]}, "embed": {"target": "cpu"}}'
        with caplog.at_level(logging.WARNING):
            plan = self._fleet(monkeypatch, tmp_path, spec)
        assert sorted(launch.role for launch in plan.launches) == [
            WorkerRole.CHAT,
            WorkerRole.EMBED,
        ]
        assert plan.refused_roles == {WorkerRole.VISION: self._no_entry("vision")}
        assert self._no_entry("vision") in caplog.messages
        assert "automatic placement" not in caplog.text

    def test_every_role_with_no_entry_is_refused_by_name(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        plan = self._fleet(monkeypatch, tmp_path, '{"embed": {"target": "cpu"}}')
        assert [launch.role for launch in plan.launches] == [WorkerRole.EMBED]
        assert plan.refused_roles == {
            WorkerRole.CHAT: self._no_entry("chat"),
            WorkerRole.VISION: self._no_entry("vision"),
        }

    def test_a_spec_of_cards_with_no_entry_for_a_role_still_falls_back(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        with caplog.at_level(logging.WARNING):
            plan = self._fleet(monkeypatch, tmp_path, '{"chat": {"devices": [0]}}')
        assert sorted(launch.role for launch in plan.launches) == sorted(self.ROLES)
        assert plan.refused_roles == {}
        assert "using automatic placement instead" in caplog.text


class TestSelfCheckRefusesWhatServingRefuses:
    def test_a_cpu_role_on_a_build_without_cpu_is_refused_before_any_launch(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        from lilbee.core.config import cfg

        monkeypatch.setattr(cfg, "placement", '{"embed": {"target": "cpu"}}')
        _help(monkeypatch, OLD_HELP)
        monkeypatch.setattr(type(LLAMA), "binary", lambda _self: tmp_path / "server")

        def never(*_a, **_k):
            raise AssertionError("the check planned a launch")

        monkeypatch.setattr(planning, "_launch_for", never)
        with pytest.raises(TargetRefusedError) as caught:
            planning.build_single_role_launch(WorkerRole.EMBED, tmp_path / "m.gguf", engine=LLAMA)
        assert caught.value.reasons == {
            WorkerRole.EMBED: (
                "embed: this engine's installed build cannot run on the CPU. "
                "Choose a GPU or install the CPU build."
            )
        }

    def test_a_build_that_cannot_load_gives_its_load_error_not_a_target_refusal(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """A binary that fails at load prints no help, which must not read as no cpu target."""
        from lilbee.core.config import cfg

        monkeypatch.setattr(cfg, "placement", '{"embed": {"target": "cpu"}}')
        _help(monkeypatch, "")
        monkeypatch.setattr(type(LLAMA), "binary", lambda _self: tmp_path / "server")

        def cannot_load(_binary: Path, _engine: object) -> list[FleetDevice]:
            raise EngineDllMissingError("The engine could not start (status 0xC0000135).")

        monkeypatch.setattr(planning, "_plan_devices", cannot_load)
        with pytest.raises(EngineDllMissingError, match="0xC0000135"):
            planning.build_single_role_launch(WorkerRole.EMBED, tmp_path / "m.gguf", engine=LLAMA)


class TestAbsentTargetIsNone:
    def test_a_cpu_role_always_stores_and_prints_its_target(self) -> None:
        spec = PlacementSpec({WorkerRole.EMBED: RolePlacement(devices=(), target=RoleTarget.CPU)})
        assert spec.to_json() == '{"embed": {"target": "cpu"}}'

    def test_a_spec_with_no_target_key_stores_no_target(self) -> None:
        raw = '{"chat": {"devices": [0]}}'
        spec = PlacementSpec.from_json(raw)
        assert spec.roles[WorkerRole.CHAT] == RolePlacement(devices=(0,))
        assert spec.to_json() == raw


class TestSelfCheckUsesTheRoleTarget:
    """The self-check builds the launch serving builds, so a cpu role is checked on the CPU."""

    def _launch(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, placement: str | None):
        from lilbee.core.config import cfg

        monkeypatch.setattr(cfg, "placement", placement)
        monkeypatch.setattr(
            planning,
            "_plan_devices",
            lambda _b, _e: [FleetDevice("Vulkan", 0, "Vulkan0", 24 * GIB, 23 * GIB)],
        )
        model = tmp_path / "m.gguf"
        model.write_bytes(b"x" * 1000)
        _help(monkeypatch, LLAMA_HELP)
        monkeypatch.setattr(type(LLAMA), "binary", lambda _self: tmp_path / "server")
        monkeypatch.setattr(
            "lilbee.providers.fleet.engines.llama.read_gguf_metadata", lambda _p: {}
        )
        monkeypatch.setattr(planning, "_role_ctx", lambda _r, _p, _m, *_a, engine: 4096)
        monkeypatch.setattr(
            "lilbee.providers.fleet.engines.llama.llama_server_runtime_env", lambda binary: {}
        )
        monkeypatch.setattr(
            planning, "_peak_estimator", lambda *_a: lambda _r, ratio, _cards: (1,) * len(ratio)
        )
        return planning.build_single_role_launch(WorkerRole.EMBED, model, engine=LLAMA)

    def test_cpu_role_is_checked_with_no_card_layers(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        launch = self._launch(monkeypatch, tmp_path, '{"embed": {"target": "cpu"}}')
        assert _flag(launch.argv, "--n-gpu-layers") == "0"
        assert _flag(launch.argv, "--device") == "none"

    def test_role_with_no_entry_in_a_spec_off_the_cards_is_refused_as_serving_refuses_it(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        with pytest.raises(TargetRefusedError) as caught:
            self._launch(monkeypatch, tmp_path, '{"chat": {"target": "cpu"}}')
        assert caught.value.reasons == {
            WorkerRole.EMBED: (
                "embed has a model but the placement has no entry for it. "
                "Add an entry for embed with devices or a target, or clear the placement."
            )
        }

    def test_role_with_a_card_entry_beside_a_cpu_role_keeps_its_card(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        launch = self._launch(
            monkeypatch, tmp_path, '{"embed": {"devices": [0]}, "chat": {"target": "cpu"}}'
        )
        assert _flag(launch.argv, "--n-gpu-layers") == "-1"
        assert _flag(launch.argv, "--device") == "Vulkan0"

    def test_role_with_no_entry_in_a_spec_of_cards_is_checked_on_the_card(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        launch = self._launch(monkeypatch, tmp_path, '{"chat": {"devices": [0]}}')
        assert _flag(launch.argv, "--n-gpu-layers") == "-1"
        assert _flag(launch.argv, "--device") == "Vulkan0"

    def test_no_placement_is_checked_on_the_card(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        launch = self._launch(monkeypatch, tmp_path, None)
        assert _flag(launch.argv, "--device") == "Vulkan0"

    def test_role_with_no_entry_beside_auto_entries_only_is_checked_as_serving_plans_it(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        launch = self._launch(monkeypatch, tmp_path, '{"chat": {"target": "auto"}}')
        assert _flag(launch.argv, "--device") == "Vulkan0"


class TestMessagesNameTheFix:
    def test_unknown_role_lists_the_roles(self) -> None:
        with pytest.raises(PlacementError) as caught:
            PlacementSpec.from_json('{"gpu0": {"target": "cpu"}}')
        assert str(caught.value) == (
            "unknown role 'gpu0' in placement. Use one of these roles: chat, embed, rerank, vision."
        )

    def test_role_with_no_entry_names_the_entry_to_add(self) -> None:
        spec = PlacementSpec.from_json('{"embed": {"target": "cpu"}}')
        with pytest.raises(TargetRefusedError) as caught:
            placement_from_spec(
                spec, (WorkerRole.CHAT, WorkerRole.EMBED), {0: 8 * GIB}, estimate_peak=_no_estimate
            )
        reason = (
            "chat has a model but the placement has no entry for it. "
            "Add an entry for chat with devices or a target, or clear the placement."
        )
        assert str(caught.value) == reason
        assert caught.value.reasons == {WorkerRole.CHAT: reason}
