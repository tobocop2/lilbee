"""The engine's own cap on the chat window reaches every site that sizes or reports the window."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from lilbee.catalog import pull_fit
from lilbee.cli.launchers import server as launcher_server
from lilbee.core.config import cfg
from lilbee.providers.fleet import planning as planning_mod
from lilbee.providers.fleet.devices import FleetDevice
from lilbee.providers.fleet.engines.openvino import OPENVINO
from lilbee.providers.fleet.engines.ovms import OVMS
from lilbee.providers.fleet.placement import InstancePlan
from lilbee.providers.fleet.placement_spec import PlacementSpec, RolePlacement
from lilbee.providers.roles import RoleTarget, WorkerRole

_GB = 1024**3
_META = {"context_length": "32768"}
_TRAINED_4096 = {"context_length": "4096"}
_NPU_CAP = 512


@pytest.fixture(autouse=True)
def _window_settings(monkeypatch):
    monkeypatch.setattr(cfg, "num_ctx", None, raising=False)
    monkeypatch.setattr(cfg, "num_ctx_max", None, raising=False)
    monkeypatch.setattr(cfg, "chat_n_ctx_target", 65536, raising=False)
    monkeypatch.setattr(cfg, "placement", "", raising=False)
    planning_mod.clear_ctx_downshift()
    yield
    planning_mod.clear_ctx_downshift()


def _place_chat_on(monkeypatch, target: RoleTarget) -> None:
    devices = (0,) if target is RoleTarget.GPU else ()
    spec = PlacementSpec({WorkerRole.CHAT: RolePlacement(devices=devices, target=target)})
    monkeypatch.setattr(cfg, "placement", spec.to_json(), raising=False)


class TestTheCapReachesEverySizingSite:
    def test_the_planned_window_of_an_npu_chat_is_the_cap(self, monkeypatch) -> None:
        _place_chat_on(monkeypatch, RoleTarget.NPU)
        assert planning_mod.planned_chat_ctx(Path("/m"), _META, engine=OPENVINO) == _NPU_CAP

    def test_the_planned_window_of_a_chat_on_a_card_has_no_cap(self, monkeypatch) -> None:
        _place_chat_on(monkeypatch, RoleTarget.GPU)
        assert planning_mod.planned_chat_ctx(Path("/m"), _META, engine=OPENVINO) == 32768

    def test_a_chat_with_no_placement_has_no_cap(self) -> None:
        assert planning_mod.planned_chat_ctx(Path("/m"), _META, engine=OPENVINO) == 32768

    def test_an_auto_placement_has_no_cap(self, monkeypatch) -> None:
        _place_chat_on(monkeypatch, RoleTarget.AUTO)
        assert planning_mod.chat_ctx_cap(OPENVINO) is None

    def test_a_pin_above_the_cap_is_planned_at_the_cap(self, monkeypatch) -> None:
        _place_chat_on(monkeypatch, RoleTarget.NPU)
        monkeypatch.setattr(cfg, "num_ctx", 20000, raising=False)
        assert planning_mod.planned_chat_ctx(Path("/m"), _META, engine=OPENVINO) == _NPU_CAP

    def test_the_placement_estimate_charges_the_capped_window(self, monkeypatch) -> None:
        _place_chat_on(monkeypatch, RoleTarget.NPU)
        estimate = planning_mod._placement_estimate_ctx(
            WorkerRole.CHAT, Path("/m"), _META, engine=OPENVINO
        )
        assert estimate == _NPU_CAP

    def test_the_launcher_plans_the_capped_window(self, monkeypatch, tmp_path) -> None:
        gguf = tmp_path / "chat.gguf"
        gguf.write_bytes(b"0" * 1024)
        meta = {
            "architecture": "qwen3",
            "block_count": "36",
            "head_count": "32",
            "head_count_kv": "8",
            "key_length": "128",
            "value_length": "128",
            "context_length": "40960",
        }
        _place_chat_on(monkeypatch, RoleTarget.NPU)
        monkeypatch.setattr(cfg, "chat_model", "Qwen/Qwen3-8B-GGUF/Qwen3-8B-Q4_K_M.gguf")
        monkeypatch.setattr("lilbee.providers.engine_params.resolve_model_path", lambda _r: gguf)
        monkeypatch.setattr(type(OPENVINO), "model_meta", lambda _self, _p: meta)
        monkeypatch.setattr(
            "lilbee.app.engine_choice.resolve_engines",
            lambda _cfg: _OneEngine(OPENVINO),
        )
        assert launcher_server.planned_chat_ctx() == _NPU_CAP

    def test_the_pull_fit_plans_the_capped_window(self, monkeypatch) -> None:
        _place_chat_on(monkeypatch, RoleTarget.NPU)
        monkeypatch.setattr(type(OPENVINO), "model_meta", lambda _self, _p: _META)
        assert pull_fit._launch_ctx("org/repo", None, OPENVINO) == _NPU_CAP


class _OneEngine:
    def __init__(self, adapter) -> None:
        self._adapter = adapter

    def for_role(self, _role):
        return type("RoleEngine", (), {"adapter": self._adapter})()


def _ovms_folder(tmp_path: Path, window: int | None) -> Path:
    folder = tmp_path / f"ovms-{window}"
    folder.mkdir()
    if window is not None:
        (folder / "config.json").write_text(
            json.dumps({"max_position_embeddings": window}), encoding="utf-8"
        )
    (folder / "openvino_model.bin").write_bytes(b"x" * 4096)
    return folder


def _ovms_chat_folder(tmp_path: Path, monkeypatch) -> Path:
    """An OVMS chat folder with a 4096-token window that every model ref resolves to."""
    folder = _ovms_folder(tmp_path, 4096)
    monkeypatch.setattr(type(OVMS), "binary", lambda _self: Path("/bin/true"))
    monkeypatch.setattr("lilbee.providers.engine_params.resolve_model_path", lambda _r, f=folder: f)
    return folder


class TestOvmsWindowFeedsTheChatOnly:
    def test_the_ovms_adapter_names_a_chat_window_and_no_other_meta(self, tmp_path) -> None:
        from lilbee.providers.fleet.engines.base import ChatWindowed, role_meta

        folder = _ovms_folder(tmp_path, 4096)
        assert isinstance(OVMS, ChatWindowed)
        assert role_meta(OVMS, WorkerRole.CHAT, folder) == {"context_length": "4096"}
        assert role_meta(OVMS, WorkerRole.EMBED, folder) is None
        assert role_meta(OVMS, WorkerRole.RERANK, folder) is None

    def test_an_engine_with_one_meta_gives_it_to_every_role(self, tmp_path) -> None:
        from lilbee.providers.fleet.engines.base import role_meta

        assert role_meta(OPENVINO, WorkerRole.CHAT, tmp_path) == OPENVINO.model_meta(tmp_path)

    @pytest.mark.parametrize("role", [WorkerRole.EMBED, WorkerRole.RERANK])
    @pytest.mark.parametrize("target", [RoleTarget.NPU, RoleTarget.CPU, RoleTarget.GPU])
    def test_an_embed_and_a_rerank_launch_ignore_the_folder_window(
        self, role, target, tmp_path, monkeypatch
    ) -> None:
        monkeypatch.setattr(type(OVMS), "binary", lambda _self: Path("/bin/true"))
        device = FleetDevice("CUDA", 0, "gpu", 80 * _GB, 79 * _GB)
        seen = {}
        for window in (512, None):
            folder = _ovms_folder(tmp_path, window)
            monkeypatch.setattr(
                "lilbee.providers.engine_params.resolve_model_path", lambda _r, f=folder: f
            )
            launch = planning_mod._launch_for(
                InstancePlan(role=role, devices=(0,), target=target),
                "ref",
                {0: device},
                engine=OVMS,
            )
            seen[window] = (launch.ctx, launch.token_cap)
        assert seen[512] == seen[None]


class TestOvmsChatWindowAtEachSizingSite:
    """An OVMS chat is sized by its folder window at the launch, the estimate and the pull."""

    def test_the_chat_launch_plans_the_folder_window(self, tmp_path, monkeypatch) -> None:
        from lilbee.providers.fleet.launch import CtxLimit, CtxStep

        _ovms_chat_folder(tmp_path, monkeypatch)
        device = FleetDevice("CUDA", 0, "gpu", 80 * _GB, 79 * _GB)
        launch = planning_mod._launch_for(
            InstancePlan(role=WorkerRole.CHAT, devices=(0,), target=RoleTarget.GPU),
            "ref",
            {0: device},
            engine=OVMS,
        )
        assert launch.ctx == 4096
        assert launch.ctx_steps == (CtxStep(CtxLimit.TRAINED_WINDOW, 4096),)

    def test_the_placement_estimate_charges_the_folder_window(self, tmp_path, monkeypatch) -> None:
        _ovms_chat_folder(tmp_path, monkeypatch)
        asked = []
        real = type(OVMS).estimate_memory

        def spy(self, request):
            asked.append(request.ctx)
            return real(self, request)

        monkeypatch.setattr(type(OVMS), "estimate_memory", spy)
        planning_mod._estimate_role(WorkerRole.CHAT, "ref", engine=OVMS)
        assert asked
        assert set(asked) == {4096}

    def test_the_pull_fit_plans_the_folder_window(self) -> None:
        assert pull_fit._launch_ctx("org/repo", {"max_position_embeddings": 4096}, OVMS) == 4096


class TestOvmsChatWindowAtThePlannerSites:
    """The planner's peak, split and fallback sizing read an OVMS chat folder's window."""

    def test_the_peak_estimator_charges_the_folder_window(self, tmp_path, monkeypatch) -> None:
        _ovms_chat_folder(tmp_path, monkeypatch)
        asked = []
        real = type(OVMS).estimate_memory

        def spy(self, request):
            asked.append(request.ctx)
            return real(self, request)

        monkeypatch.setattr(type(OVMS), "estimate_memory", spy)
        estimate = planning_mod._peak_estimator({WorkerRole.CHAT: "ref"}, {WorkerRole.CHAT: OVMS})
        estimate(WorkerRole.CHAT, (1,), (0,))
        assert asked
        assert set(asked) == {4096}

    def test_the_split_objective_aims_at_the_folder_window(self, tmp_path, monkeypatch) -> None:
        _ovms_chat_folder(tmp_path, monkeypatch)
        fit, target = planning_mod._chat_split_ctx_objective(
            {WorkerRole.CHAT: "ref"}, {WorkerRole.CHAT: OVMS}
        )
        assert fit is not None
        assert target == 4096

    def test_the_fallback_floor_sizes_the_folder_window(self, tmp_path, monkeypatch) -> None:
        _ovms_chat_folder(tmp_path, monkeypatch)
        asked = []

        def floor(weights, *, ctx, **_kwargs):
            asked.append(ctx)
            return weights

        monkeypatch.setattr(planning_mod, "_analytic_footprint_floor", floor)
        planning_mod._fallback_floor_for(WorkerRole.CHAT, "ref", 1024, engine=OVMS)
        assert asked == [4096]


class TestTheTrainedWindowBoundsThePlan:
    """The planned chat window and the placement estimate stop at the trained window."""

    def test_an_unpinned_plan_stops_at_the_trained_window(self) -> None:
        assert planning_mod.planned_chat_ctx(Path("/m"), _TRAINED_4096, engine=OPENVINO) == 4096

    def test_a_pin_past_the_trained_window_is_planned_at_the_window(self, monkeypatch) -> None:
        monkeypatch.setattr(cfg, "num_ctx", 20000, raising=False)
        assert planning_mod.planned_chat_ctx(Path("/m"), _TRAINED_4096, engine=OPENVINO) == 4096

    def test_an_unreadable_window_plans_the_default(self) -> None:
        from lilbee.providers import engine_params

        meta = {"context_length": "not a number"}
        planned = planning_mod.planned_chat_ctx(Path("/m"), meta, engine=OPENVINO)
        assert planned == engine_params.DEFAULT_NUM_CTX

    def test_a_pinned_estimate_stops_at_the_trained_window(self, monkeypatch) -> None:
        monkeypatch.setattr(cfg, "num_ctx", 20000, raising=False)
        estimate = planning_mod._placement_estimate_ctx(
            WorkerRole.CHAT, Path("/m"), _TRAINED_4096, engine=OPENVINO
        )
        assert estimate == 4096

    def test_the_estimate_takes_the_chat_downshift(self) -> None:
        assert planning_mod.record_ctx_downshift(WorkerRole.CHAT)
        estimate = planning_mod._placement_estimate_ctx(
            WorkerRole.CHAT, Path("/m"), _META, engine=OPENVINO
        )
        assert estimate == 16384


class TestTheLauncherPlansAnOvmsFolder:
    """The launcher's planned window for an OVMS chat reads the folder's window."""

    _BUDGET = 123_456_789

    def _setup(self, tmp_path, monkeypatch, engine=OVMS) -> list[int | None]:
        _ovms_chat_folder(tmp_path, monkeypatch)
        budgets: list[int | None] = []

        def fit(_path, _meta, *, available_bytes, ctx_ceiling, **_kwargs):
            budgets.append(available_bytes)
            return ctx_ceiling

        monkeypatch.setattr(cfg, "chat_model", "Qwen/Qwen3-8B-GGUF/Qwen3-8B-Q4_K_M.gguf")
        monkeypatch.setattr(planning_mod, "fit_chat_ctx", fit)
        monkeypatch.setattr(planning_mod, "plan_sizing_budget", lambda _e: self._BUDGET)
        monkeypatch.setattr(
            "lilbee.app.engine_choice.resolve_engines", lambda _cfg: _OneEngine(engine)
        )
        return budgets

    def test_an_unpinned_plan_is_the_folder_window(self, tmp_path, monkeypatch) -> None:
        budgets = self._setup(tmp_path, monkeypatch)
        assert launcher_server.planned_chat_ctx() == 4096
        assert budgets == [self._BUDGET]

    @pytest.mark.parametrize(("pin", "planned"), [(20000, 4096), (2048, 2048)])
    def test_a_pin_is_planned_within_the_folder_window(
        self, pin, planned, tmp_path, monkeypatch
    ) -> None:
        self._setup(tmp_path, monkeypatch)
        monkeypatch.setattr(cfg, "num_ctx", pin, raising=False)
        assert launcher_server.planned_chat_ctx() == planned

    def test_a_pin_with_an_unreadable_window_is_planned_as_pinned(
        self, tmp_path, monkeypatch
    ) -> None:
        self._setup(tmp_path, monkeypatch, engine=OPENVINO)
        monkeypatch.setattr(
            type(OPENVINO), "model_meta", lambda _self, _p: {"context_length": "not a number"}
        )
        monkeypatch.setattr(cfg, "num_ctx", 20000, raising=False)
        assert launcher_server.planned_chat_ctx() == 20000
