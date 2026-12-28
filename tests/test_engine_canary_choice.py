"""Where the canary gates a role: the engine choice, the engine service and the launch."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from lilbee.app import engine_service
from lilbee.app.engine_service import EngineRefusedError
from lilbee.catalog import runnable
from lilbee.catalog.types import ModelFormat
from lilbee.core.config import cfg
from lilbee.providers.base import ProviderError
from lilbee.providers.fleet.engines import canary, canary_serve
from lilbee.providers.fleet.engines.base import EngineName
from lilbee.providers.fleet.engines.canary import CanaryResults
from lilbee.providers.fleet.engines.choice import ADAPTERS, choose_engine
from lilbee.providers.fleet.engines.host_gate import HostGate
from lilbee.providers.fleet.engines.openvino import OPENVINO, OpenvinoAdapter
from lilbee.providers.roles import RoleTarget, WorkerRole
from tests.test_engine_canary import REFERENCE, Asker, _with_one_turned

OV = EngineName.OPENVINO
L = EngineName.LLAMA
GGUF = ModelFormat.GGUF


@pytest.fixture
def ov_model(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A model file, an installed OpenVINO engine, and an empty store of canary results."""
    path = tmp_path / "e.gguf"
    path.write_bytes(b"GGUF" + b"x" * 64)
    monkeypatch.setattr(OpenvinoAdapter, "_installed_tool", lambda self: path)
    monkeypatch.setattr(canary, "RESULTS", CanaryResults())
    monkeypatch.setattr(cfg, "placement", None)
    return path


def _ask_with(monkeypatch: pytest.MonkeyPatch, candidate: Any) -> Asker:
    asker = Asker({EngineName.LLAMA: REFERENCE, EngineName.OPENVINO: candidate})
    monkeypatch.setattr(canary_serve, "ask", asker)
    return asker


class TestRequireServes:
    def test_a_passing_canary_accepts_openvino_for_embed(
        self, ov_model: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        asker = _ask_with(monkeypatch, REFERENCE)
        engine_service._require_serves(OV, WorkerRole.EMBED, str(ov_model))
        assert [r[2] for r in asker.runs] == [RoleTarget.CPU, RoleTarget.CPU]

    def test_a_failing_canary_refuses_with_the_distance_and_the_limit(
        self, ov_model: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _ask_with(monkeypatch, _with_one_turned(8.19e-3))
        with pytest.raises(EngineRefusedError) as refused:
            engine_service._require_serves(OV, WorkerRole.EMBED, str(ov_model))
        assert str(refused.value) == (
            "Engine openvino is refused for embed: the largest distance from llama.cpp is "
            "8.19e-03 and the limit is 2.50e-03. Choose llama.cpp for this role."
        )

    def test_an_engine_that_cannot_compute_the_model_is_refused_with_its_reason(
        self, ov_model: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        failure = canary_serve.CanaryUnansweredError("the engine failed a request: HTTP 500")
        _ask_with(monkeypatch, failure)
        with pytest.raises(EngineRefusedError, match="the engine failed a request: HTTP 500"):
            engine_service._require_serves(OV, WorkerRole.EMBED, str(ov_model))

    def test_a_model_that_is_not_installed_is_refused(
        self, ov_model: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        asker = _ask_with(monkeypatch, REFERENCE)
        with pytest.raises(EngineRefusedError, match="the model file was not found"):
            engine_service._require_serves(OV, WorkerRole.EMBED, "m.gguf")
        assert asker.runs == []

    def test_the_target_of_the_role_in_the_placement_is_the_device_of_the_canary(
        self, ov_model: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(cfg, "placement", '{"embed": {"target": "npu"}}')
        asker = _ask_with(monkeypatch, REFERENCE)
        engine_service._require_serves(OV, WorkerRole.EMBED, str(ov_model))
        assert [r[2] for r in asker.runs] == [RoleTarget.CPU, RoleTarget.NPU]

    def test_a_placement_with_no_entry_for_the_role_runs_the_canary_on_the_cpu(
        self, ov_model: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(cfg, "placement", '{"chat": {"target": "npu"}}')
        asker = _ask_with(monkeypatch, REFERENCE)
        engine_service._require_serves(OV, WorkerRole.EMBED, str(ov_model))
        assert asker.runs[-1][2] is RoleTarget.CPU

    def test_chat_needs_no_canary(self, ov_model: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        asker = _ask_with(monkeypatch, REFERENCE)
        engine_service._require_serves(OV, WorkerRole.CHAT, str(ov_model))
        assert asker.runs == []

    def test_vision_stays_refused_as_not_served(self, ov_model: Path) -> None:
        with pytest.raises(EngineRefusedError, match=r"Engine openvino does not serve vision\."):
            engine_service._require_serves(OV, WorkerRole.VISION, str(ov_model))

    def test_the_choice_through_the_use_case_runs_the_canary(
        self, ov_model: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(cfg, "embedding_model", str(ov_model))
        monkeypatch.setitem(ADAPTERS, OV, OPENVINO)
        _ask_with(monkeypatch, _with_one_turned(8.19e-3))
        with pytest.raises(EngineRefusedError, match=r"Choose llama\.cpp for this role"):
            engine_service.use_for_role(WorkerRole.EMBED, str(ov_model), "openvino")


class TestRequireCanary:
    """The choice-time canary reads the model file through the registry of the services."""

    def test_the_model_is_resolved_through_the_registry_of_the_services(
        self, ov_model: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        registry = object()
        monkeypatch.setattr(
            engine_service, "peek_services", lambda: SimpleNamespace(registry=registry)
        )
        resolved: list[tuple[str, object]] = []

        def _resolve(model: str, reg: object) -> Path:
            resolved.append((model, reg))
            return ov_model

        monkeypatch.setattr(engine_service, "resolve_model_path", _resolve)
        asker = _ask_with(monkeypatch, REFERENCE)
        engine_service._require_serves(OV, WorkerRole.EMBED, "org/repo/e.gguf")
        assert resolved == [("org/repo/e.gguf", registry)]
        assert asker.models == [ov_model, ov_model]

    def test_with_no_services_the_registry_reads_the_models_folder(
        self, ov_model: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(engine_service, "peek_services", lambda: None)
        monkeypatch.setattr(cfg, "models_dir", tmp_path / "models")
        made: list[Path] = []

        def _registry(models_dir: Path) -> object:
            made.append(models_dir)
            return ("registry", models_dir)

        monkeypatch.setattr(engine_service, "ModelRegistry", _registry)
        resolved: list[tuple[str, object]] = []

        def _resolve(model: str, reg: object) -> Path:
            resolved.append((model, reg))
            return ov_model

        monkeypatch.setattr(engine_service, "resolve_model_path", _resolve)
        _ask_with(monkeypatch, REFERENCE)
        engine_service._require_serves(OV, WorkerRole.EMBED, "org/repo/e.gguf")
        assert made == [tmp_path / "models"]
        assert resolved == [("org/repo/e.gguf", ("registry", tmp_path / "models"))]

    def test_a_model_the_registry_cannot_resolve_is_checked_by_its_own_path(
        self, ov_model: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def _unresolved(model: str, reg: object) -> Path:
            raise ProviderError("no such model")

        monkeypatch.setattr(engine_service, "resolve_model_path", _unresolved)
        asker = _ask_with(monkeypatch, REFERENCE)
        engine_service._require_serves(OV, WorkerRole.EMBED, str(ov_model))
        assert asker.models == [ov_model, ov_model]


class TestChoice:
    @pytest.fixture(autouse=True)
    def _host_passes(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(type(ADAPTERS[OV]), "host_gate", lambda _self, _host: HostGate(True))

    def _ask(self, role: WorkerRole | None, **kw: Any) -> Any:
        base: dict[str, Any] = {
            "fmt": GGUF,
            "host": lambda: None,
            "installed": {L: {GGUF}, OV: {GGUF}},
            "preferred": "auto",
            "override": None,
            "role": role,
        }
        return choose_engine(**{**base, **kw})

    @pytest.mark.parametrize("role", [WorkerRole.EMBED, WorkerRole.RERANK])
    def test_an_explicit_openvino_choice_for_a_gated_role_stands(self, role: WorkerRole) -> None:
        got = self._ask(role, override="openvino")
        assert (got.name, got.notice) == (OV, None)

    @pytest.mark.parametrize("role", [WorkerRole.EMBED, WorkerRole.RERANK])
    def test_a_global_openvino_preference_leaves_a_gated_role_on_the_default(
        self, role: WorkerRole
    ) -> None:
        got = self._ask(role, preferred="openvino")
        assert (got.name, got.notice) == (L, None)

    def test_a_global_openvino_preference_still_serves_chat(self) -> None:
        got = self._ask(WorkerRole.CHAT, preferred="openvino")
        assert (got.name, got.notice) == (OV, None)

    def test_an_explicit_openvino_choice_for_vision_falls_to_the_default(self) -> None:
        got = self._ask(WorkerRole.VISION, override="openvino")
        assert got.name is L
        assert "does not serve this role" in got.notice

    @pytest.mark.parametrize("role", [WorkerRole.EMBED, WorkerRole.RERANK])
    def test_auto_never_picks_openvino_for_a_gated_role(self, role: WorkerRole) -> None:
        got = self._ask(role, installed={OV: {GGUF}}, host=runnable.session_host)
        assert got.name is None
        assert self._ask(role).name is L
