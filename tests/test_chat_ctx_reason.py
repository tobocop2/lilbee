"""A chat window below the configured one carries the reason it was lowered."""

from __future__ import annotations

import logging
from pathlib import Path

from lilbee.core.config import cfg
from lilbee.providers.fleet import planning as planning_mod
from lilbee.providers.fleet.devices import FleetDevice
from lilbee.providers.fleet.engines import LLAMA
from lilbee.providers.fleet.launch import CtxLimit, CtxStep, InstanceLaunch, ctx_steps_text
from lilbee.providers.fleet.placement import InstancePlan
from lilbee.providers.roles import WorkerRole

_GB = 1024**3
_TARGET = 65536


def _chat_launch(
    tmp_path: Path,
    monkeypatch,
    *,
    trained: int,
    ceiling: int | None = None,
    steps: int = 0,
    pin: int | None = None,
    stale_step: bool = False,
) -> InstanceLaunch:
    model = tmp_path / "m.gguf"
    model.write_bytes(b"x" * 1000)
    meta = {"context_length": str(trained)}
    monkeypatch.setattr(cfg, "num_ctx", pin, raising=False)
    monkeypatch.setattr(cfg, "chat_n_ctx_target", _TARGET, raising=False)
    monkeypatch.setattr(cfg, "num_ctx_max", ceiling, raising=False)
    monkeypatch.setattr(type(LLAMA), "model_meta", lambda _self, _path: meta)
    monkeypatch.setattr("lilbee.providers.engine_params.resolve_model_path", lambda _r: model)
    monkeypatch.setattr(
        "lilbee.providers.fleet.engines.llama.resolve_llama_server",
        lambda: Path("/bin/llama-server"),
    )
    planning_mod.clear_ctx_downshift()
    device = FleetDevice("CUDA", 0, "gpu", 80 * _GB, 79 * _GB)
    plan = InstancePlan(role=WorkerRole.CHAT, devices=(0,))
    try:
        planning_mod._launch_for(plan, "ref", {0: device}, engine=LLAMA)
        for _ in range(steps):
            assert planning_mod.record_ctx_downshift(WorkerRole.CHAT)
        if stale_step:
            planning_mod._ctx_downshift_store.step(WorkerRole.CHAT)
        return planning_mod._launch_for(plan, "ref", {0: device}, engine=LLAMA)
    finally:
        planning_mod.clear_ctx_downshift()


T = CtxLimit.TRAINED_WINDOW
C = CtxLimit.CEILING
R = CtxLimit.LOAD_RETRY


class TestLaunchRecordsEachStep:
    def test_a_window_nothing_lowers_records_no_step(self, tmp_path, monkeypatch) -> None:
        launch = _chat_launch(tmp_path, monkeypatch, trained=131072)
        assert (launch.ctx, launch.ctx_steps) == (_TARGET, ())

    def test_a_trained_window_equal_to_the_target_records_no_step(
        self, tmp_path, monkeypatch
    ) -> None:
        launch = _chat_launch(tmp_path, monkeypatch, trained=_TARGET)
        assert (launch.ctx, launch.ctx_steps) == (_TARGET, ())

    def test_the_trained_window_is_recorded(self, tmp_path, monkeypatch) -> None:
        launch = _chat_launch(tmp_path, monkeypatch, trained=32768)
        assert (launch.ctx, launch.ctx_steps) == (32768, (CtxStep(T, 32768),))

    def test_the_num_ctx_max_ceiling_is_recorded(self, tmp_path, monkeypatch) -> None:
        launch = _chat_launch(tmp_path, monkeypatch, trained=131072, ceiling=32768)
        assert (launch.ctx, launch.ctx_steps) == (32768, (CtxStep(C, 32768),))

    def test_a_load_retry_is_recorded_with_its_step_count(self, tmp_path, monkeypatch) -> None:
        launch = _chat_launch(tmp_path, monkeypatch, trained=131072, steps=1)
        assert (launch.ctx, launch.ctx_steps) == (32768, (CtxStep(R, 1),))

    def test_the_trained_window_and_a_retry_compose(self, tmp_path, monkeypatch) -> None:
        launch = _chat_launch(tmp_path, monkeypatch, trained=32768, steps=1)
        assert (launch.ctx, launch.ctx_steps) == (16384, (CtxStep(T, 32768), CtxStep(R, 1)))

    def test_two_retries_count_two(self, tmp_path, monkeypatch) -> None:
        launch = _chat_launch(tmp_path, monkeypatch, trained=131072, steps=2)
        assert (launch.ctx, launch.ctx_steps) == (16384, (CtxStep(R, 2),))

    def test_a_ceiling_and_a_retry_compose(self, tmp_path, monkeypatch) -> None:
        launch = _chat_launch(tmp_path, monkeypatch, trained=131072, ceiling=32768, steps=1)
        assert (launch.ctx, launch.ctx_steps) == (16384, (CtxStep(C, 32768), CtxStep(R, 1)))

    def test_a_trained_window_equal_to_the_ceiling_names_both(self, tmp_path, monkeypatch) -> None:
        launch = _chat_launch(tmp_path, monkeypatch, trained=32768, ceiling=32768)
        assert launch.ctx_steps == (CtxStep(T, 32768), CtxStep(C, 32768))

    def test_a_ceiling_above_the_trained_window_is_not_named(self, tmp_path, monkeypatch) -> None:
        launch = _chat_launch(tmp_path, monkeypatch, trained=16384, ceiling=32768)
        assert (launch.ctx, launch.ctx_steps) == (16384, (CtxStep(T, 16384),))

    def test_a_pin_keeps_the_trained_step_and_ignores_a_stale_retry(
        self, tmp_path, monkeypatch
    ) -> None:
        launch = _chat_launch(tmp_path, monkeypatch, trained=32768, pin=65536, stale_step=True)
        assert (launch.ctx, launch.ctx_steps) == (32768, (CtxStep(T, 32768),))


class TestStepsFromTheLoweringNotTheNumbers:
    def test_a_retry_that_halved_nothing_records_no_step(self, tmp_path, monkeypatch) -> None:
        _chat_launch(tmp_path, monkeypatch, trained=2048)
        planning_mod.apply_ctx_downshift(WorkerRole.CHAT, 2048)
        planning_mod._ctx_downshift_store.step(WorkerRole.CHAT)
        steps = planning_mod._ctx_steps(
            tmp_path / "m.gguf", {"context_length": "2048"}, ctx=2048, engine_cap=None
        )
        planning_mod.clear_ctx_downshift()
        assert steps == (CtxStep(T, 2048),)

    def test_a_window_a_memory_fit_chose_names_no_limit_it_merely_equals(
        self, tmp_path, monkeypatch
    ) -> None:
        _chat_launch(tmp_path, monkeypatch, trained=131072)
        monkeypatch.setattr(cfg, "num_ctx_max", 131072, raising=False)
        planning_mod.apply_ctx_downshift(WorkerRole.CHAT, 131072)
        steps = planning_mod._ctx_steps(
            tmp_path / "m.gguf", {"context_length": "131072"}, ctx=131072, engine_cap=None
        )
        planning_mod.clear_ctx_downshift()
        assert steps == ()

    def test_a_fit_below_the_halved_window_names_no_retry(self, tmp_path, monkeypatch) -> None:
        _chat_launch(tmp_path, monkeypatch, trained=131072)
        planning_mod.apply_ctx_downshift(WorkerRole.CHAT, 65536)
        planning_mod._ctx_downshift_store.step(WorkerRole.CHAT)
        meta = {"context_length": "131072"}
        fit = planning_mod._ctx_steps(tmp_path / "m.gguf", meta, ctx=20000, engine_cap=None)
        halved = planning_mod._ctx_steps(tmp_path / "m.gguf", meta, ctx=32768, engine_cap=None)
        planning_mod.clear_ctx_downshift()
        assert (fit, halved) == ((), (CtxStep(R, 1),))


class TestStepsReachTheOperator:
    def test_the_steps_survive_the_state_round_trip(self) -> None:
        steps = (CtxStep(T, 32768), CtxStep(R, 2))
        launch = InstanceLaunch(
            role=WorkerRole.CHAT, argv=[], env_overrides={}, model="m", ctx_steps=steps
        )
        assert InstanceLaunch.from_state(launch.to_state()).ctx_steps == steps

    def test_the_stored_record_holds_each_limit_code_exactly(self) -> None:
        steps = (CtxStep(T, 32768), CtxStep(C, 16384), CtxStep(R, 2))
        launch = InstanceLaunch(
            role=WorkerRole.CHAT, argv=[], env_overrides={}, model="m", ctx_steps=steps
        )
        assert launch.to_state()["ctx_steps"] == [
            {"limit": "trained_window", "value": 32768},
            {"limit": "num_ctx_max", "value": 16384},
            {"limit": "load_retry", "value": 2},
        ]

    def test_the_npu_cap_names_its_own_limit_in_one_sentence(self) -> None:
        step = CtxStep(CtxLimit.NPU_CAP, 512)
        assert step.to_state() == {"limit": "npu_cap", "value": 512}
        assert ctx_steps_text((step,)) == "The NPU engine runs a 512-token context, its own limit."


class TestEngineCapIsPlanned:
    def _npu_launch(
        self,
        tmp_path,
        monkeypatch,
        *,
        trained: int,
        pin: int | None = None,
        ceiling: int | None = None,
    ) -> InstanceLaunch:
        from lilbee.providers.fleet.engines import openvino as ov
        from lilbee.providers.fleet.openvino_listing import ListedDevice
        from lilbee.providers.roles import RoleTarget

        model = tmp_path / "m.gguf"
        model.write_bytes(b"x" * 1000)
        listing = (ListedDevice("NPU", "x"),)
        monkeypatch.setattr(type(ov.OPENVINO), "_listed", staticmethod(lambda _b: listing))
        monkeypatch.setattr(type(ov.OPENVINO), "binary", lambda _self: Path("/bin/true"))
        monkeypatch.setattr(
            type(ov.OPENVINO), "model_meta", lambda _self, _p: {"context_length": str(trained)}
        )
        monkeypatch.setattr("lilbee.providers.engine_params.resolve_model_path", lambda _r: model)
        monkeypatch.setattr(cfg, "num_ctx", pin, raising=False)
        monkeypatch.setattr(cfg, "chat_n_ctx_target", _TARGET, raising=False)
        monkeypatch.setattr(cfg, "num_ctx_max", ceiling, raising=False)
        planning_mod.clear_ctx_downshift()
        device = FleetDevice("CUDA", 0, "gpu", 80 * _GB, 79 * _GB)
        plan = InstancePlan(role=WorkerRole.CHAT, devices=(0,), target=RoleTarget.NPU)
        try:
            return planning_mod._launch_for(plan, "ref", {0: device}, engine=ov.OPENVINO)
        finally:
            planning_mod.clear_ctx_downshift()

    def test_the_planned_window_is_the_one_the_process_starts_with(
        self, tmp_path, monkeypatch
    ) -> None:
        launch = self._npu_launch(tmp_path, monkeypatch, trained=32768)
        started = int(launch.argv[launch.argv.index("--ctx-size") + 1])
        assert (launch.ctx, started) == (512, 512)

    def test_the_cap_is_named_and_the_trained_window_above_it_is_not(
        self, tmp_path, monkeypatch
    ) -> None:
        launch = self._npu_launch(tmp_path, monkeypatch, trained=32768)
        assert launch.ctx_steps == (CtxStep(CtxLimit.NPU_CAP, 512),)

    def test_a_window_below_the_cap_is_planned_as_it_is(self, tmp_path, monkeypatch) -> None:
        launch = self._npu_launch(tmp_path, monkeypatch, trained=32768, pin=200)
        started = int(launch.argv[launch.argv.index("--ctx-size") + 1])
        assert (launch.ctx, started, launch.ctx_steps) == (200, 200, ())

    def test_the_cap_and_a_setting_that_tie_name_the_cap_alone(self, tmp_path, monkeypatch) -> None:
        launch = self._npu_launch(tmp_path, monkeypatch, trained=32768, ceiling=512)
        assert launch.ctx_steps == (CtxStep(CtxLimit.NPU_CAP, 512),)
        assert ctx_steps_text(launch.ctx_steps) == (
            "The NPU engine runs a 512-token context, its own limit."
        )

    def test_a_trained_window_below_the_cap_stays_the_reason(self, tmp_path) -> None:
        meta = {"context_length": "256"}
        steps = planning_mod._ctx_steps(tmp_path / "m.gguf", meta, ctx=256, engine_cap=512)
        assert steps == (CtxStep(T, 256),)

    def test_a_record_without_steps_loads_with_none(self) -> None:
        launch = InstanceLaunch(role=WorkerRole.CHAT, argv=[], env_overrides={}, model="m")
        state = launch.to_state()
        del state["ctx_steps"]
        assert InstanceLaunch.from_state(state).ctx_steps == ()

    def test_the_text_names_each_step_in_order(self) -> None:
        text = ctx_steps_text((CtxStep(T, 32768), CtxStep(R, 1)))
        assert text == (
            "The model was trained for a 32768-token window. "
            "The engine ran out of device memory on load, so the context was halved "
            "1 time(s) to retry."
        )

    def test_the_ceiling_text_names_the_setting_and_value(self) -> None:
        assert ctx_steps_text((CtxStep(C, 32768),)) == (
            "The num_ctx_max setting caps the context at 32768."
        )

    def test_no_steps_give_no_text(self) -> None:
        assert ctx_steps_text(()) is None

    def test_the_downsize_warning_carries_every_step(self, caplog) -> None:
        launch = InstanceLaunch(
            role=WorkerRole.CHAT,
            argv=[],
            env_overrides={},
            model="m",
            slots=1,
            ctx=16384,
            built_ctx_target=_TARGET,
            ctx_steps=(CtxStep(T, 32768), CtxStep(R, 1)),
        )
        with caplog.at_level(logging.WARNING, logger="lilbee.providers.fleet.planning"):
            planning_mod.warn_when_chat_downsized(launch)
        message = caplog.records[0].message
        assert "trained for a 32768-token window" in message
        assert "halved 1 time(s)" in message
        assert "1 time(s) to retry. Requests beyond 1 at once" in message

    def test_a_downsize_with_no_step_names_no_reason(self, caplog) -> None:
        launch = InstanceLaunch(
            role=WorkerRole.CHAT,
            argv=[],
            env_overrides={},
            model="m",
            slots=1,
            ctx=8192,
            built_ctx_target=_TARGET,
        )
        with caplog.at_level(logging.WARNING, logger="lilbee.providers.fleet.planning"):
            planning_mod.warn_when_chat_downsized(launch)
        message = caplog.records[0].message
        assert "trained for" not in message
        assert "x 65536 context). Requests beyond 1 at once" in message


class TestEngineCapCensus:
    def test_only_the_openvino_engine_caps_a_context_and_only_on_the_npu(self) -> None:
        from lilbee.providers.fleet.engines.base import EngineName
        from lilbee.providers.fleet.engines.choice import ADAPTERS
        from lilbee.providers.roles import RoleTarget

        capped = {
            (name, target): adapter.ctx_cap(target)
            for name, adapter in ADAPTERS.items()
            for target in RoleTarget
            if adapter.ctx_cap(target) is not None
        }
        assert len(ADAPTERS) >= 8
        assert capped == {(EngineName.OPENVINO, RoleTarget.NPU): 512}
