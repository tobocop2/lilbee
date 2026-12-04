"""The canary that an engine passes before it serves embed or rerank on a model file."""

from __future__ import annotations

import math
import os
import subprocess
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest

from lilbee.data.store.canary import CANARY_TEXTS
from lilbee.providers.base import ProviderError
from lilbee.providers.fleet.engines import canary, canary_serve
from lilbee.providers.fleet.engines.base import EngineName
from lilbee.providers.fleet.engines.canary import (
    ENGINE_CANARY_MAX_DISTANCE,
    CanaryResults,
    CanaryVerdict,
    embed_verdict,
    rerank_verdict,
)
from lilbee.providers.fleet.engines.canary_serve import CanaryUnansweredError
from lilbee.providers.fleet.engines.llama import LLAMA
from lilbee.providers.fleet.engines.openvino import OPENVINO, OpenvinoAdapter
from lilbee.providers.roles import RerankMode, RoleTarget, WorkerRole
from tests.conformance.fake_adapter import FAKE
from tests.conformance.fake_engine import Behaviour, FakeEngine

DIM = 16


def _vector(seed: int) -> list[float]:
    return [math.sin(seed * 7 + i) + 1.5 for i in range(DIM)]


REFERENCE = [_vector(i) for i in range(len(CANARY_TEXTS))]


def _turned(vector: list[float], distance: float) -> list[float]:
    """A vector at exactly *distance* cosine distance from *vector*."""
    norm = math.sqrt(sum(x * x for x in vector))
    unit = [x / norm for x in vector]
    other = [1.0 if i == 0 else 0.0 for i in range(DIM)]
    dot = sum(a * b for a, b in zip(unit, other, strict=True))
    ortho = [b - dot * a for a, b in zip(unit, other, strict=True)]
    size = math.sqrt(sum(x * x for x in ortho))
    cos = 1.0 - distance
    sin = math.sqrt(1.0 - cos * cos)
    return [cos * a + sin * b / size for a, b in zip(unit, ortho, strict=True)]


def _with_one_turned(distance: float) -> list[list[float]]:
    return [*REFERENCE[:-1], _turned(REFERENCE[-1], distance)]


class TestEmbedVerdict:
    def test_identical_vectors_pass(self) -> None:
        assert embed_verdict(REFERENCE, [list(v) for v in REFERENCE]).ok

    @pytest.mark.parametrize("distance", [1e-4, 1.15e-3, 2.4e-3])
    def test_a_distance_under_the_limit_passes(self, distance: float) -> None:
        assert embed_verdict(REFERENCE, _with_one_turned(distance)).ok

    @pytest.mark.parametrize("distance", [2.6e-3, 8.19e-3, 0.05])
    def test_a_distance_over_the_limit_fails_and_names_both_numbers(self, distance: float) -> None:
        verdict = embed_verdict(REFERENCE, _with_one_turned(distance))
        assert not verdict.ok
        assert f"{distance:.2e}" in verdict.detail
        assert f"{ENGINE_CANARY_MAX_DISTANCE:.2e}" in verdict.detail

    def test_the_limit_sits_between_the_benign_gap_and_a_requant(self) -> None:
        assert 1.15e-3 < ENGINE_CANARY_MAX_DISTANCE < 8.19e-3

    @pytest.mark.parametrize(
        ("candidate", "words"),
        [
            (None, "no vectors"),
            ([], "no vectors"),
            (REFERENCE[:-1], "11 of 12"),
            ([v[:-1] for v in REFERENCE], "another width"),
            ([[*REFERENCE[0][:3], math.nan, *REFERENCE[0][4:]], *REFERENCE[1:]], "not a number"),
            ([[0.0] * DIM, *REFERENCE[1:]], "empty"),
        ],
        ids=["none", "empty", "short", "width", "nan", "zero"],
    )
    def test_a_fault_fails_and_says_which(self, candidate: Any, words: str) -> None:
        verdict = embed_verdict(REFERENCE, candidate)
        assert not verdict.ok
        assert words in verdict.detail

    def test_an_unusable_reference_fails(self) -> None:
        verdict = embed_verdict([[0.0] * DIM, *REFERENCE[1:]], REFERENCE)
        assert not verdict.ok
        assert verdict.detail == "llama.cpp gave a vector that cannot be compared"


SCORES = [0.9, 0.7, 0.4, 0.1, 0.05]


class TestRerankVerdict:
    def test_the_same_scores_pass(self) -> None:
        assert rerank_verdict(SCORES, list(SCORES)).ok

    def test_a_swap_of_a_near_tie_passes(self) -> None:
        reference = [0.9, 0.7, 0.4, 0.1, 0.09]
        tied = [0.9, 0.7, 0.4, 0.09, 0.1]
        assert rerank_verdict(reference, tied).ok

    def test_a_swap_of_the_top_two_fails_and_counts_the_pairs(self) -> None:
        verdict = rerank_verdict(SCORES, [0.7, 0.9, 0.4, 0.1, 0.05])
        assert not verdict.ok
        assert "swaps 1 pairs" in verdict.detail

    @pytest.mark.parametrize(
        ("candidate", "words"),
        [
            (None, "no scores"),
            (SCORES[:-1], "4 of 5"),
            ([0.9, math.nan, 0.4, 0.1, 0.05], "not a number"),
            ([0.0] * 5, "swaps 10 pairs"),
        ],
        ids=["none", "short", "nan", "equal"],
    )
    def test_a_fault_fails_and_says_which(self, candidate: Any, words: str) -> None:
        verdict = rerank_verdict(SCORES, candidate)
        assert not verdict.ok
        assert words in verdict.detail


class TestGates:
    def test_openvino_is_gated_for_embed_and_rerank_only(self) -> None:
        assert dict(canary.GATED_ROLES) == {
            EngineName.OPENVINO: frozenset({WorkerRole.EMBED, WorkerRole.RERANK})
        }
        assert [r for r in WorkerRole if canary.gates("openvino", r)] == [
            WorkerRole.EMBED,
            WorkerRole.RERANK,
        ]

    def test_its_served_roles_stay_chat(self) -> None:
        assert OPENVINO.served_roles == {WorkerRole.CHAT}

    def test_serves_counts_a_served_role_and_a_gated_one(self) -> None:
        assert canary.serves(OPENVINO, WorkerRole.CHAT)
        assert canary.serves(OPENVINO, WorkerRole.EMBED)
        assert not canary.serves(OPENVINO, WorkerRole.VISION)
        assert canary.serves(LLAMA, WorkerRole.EMBED)

    def test_the_other_engines_are_not_gated(self) -> None:
        others = [n for n in EngineName if n is not EngineName.OPENVINO]
        assert others
        assert not any(canary.gates(n, r) for n in others for r in WorkerRole)


@pytest.fixture
def model(tmp_path: Path) -> Path:
    path = tmp_path / "m.gguf"
    path.write_bytes(b"GGUF" + b"x" * 64)
    return path


class Asker:
    """Answers the canary for each engine from a table and counts the runs."""

    def __init__(self, answers: dict[str, Any]) -> None:
        self.answers = answers
        self.runs: list[tuple[str, WorkerRole, RoleTarget]] = []

    def __call__(self, adapter: Any, role: WorkerRole, model: Path, target: RoleTarget) -> Any:
        self.runs.append((adapter.name, role, target))
        answer = self.answers[adapter.name]
        if isinstance(answer, Exception):
            raise answer
        return answer


def _embed_answers(candidate: Any) -> dict[str, Any]:
    return {EngineName.LLAMA: REFERENCE, FAKE.name: candidate}


class TestCheck:
    def test_a_match_passes_and_runs_llama_on_the_cpu_first(self, model: Path) -> None:
        asker = Asker(_embed_answers([list(v) for v in REFERENCE]))
        verdict = canary.check(
            FAKE, WorkerRole.EMBED, model, RoleTarget.GPU, asker, CanaryResults()
        )
        assert verdict.ok
        assert asker.runs == [
            (EngineName.LLAMA, WorkerRole.EMBED, RoleTarget.CPU),
            (FAKE.name, WorkerRole.EMBED, RoleTarget.GPU),
        ]

    def test_a_mismatch_fails_with_the_distance(self, model: Path) -> None:
        asker = Asker(_embed_answers(_with_one_turned(8.19e-3)))
        verdict = canary.check(
            FAKE, WorkerRole.EMBED, model, RoleTarget.CPU, asker, CanaryResults()
        )
        assert not verdict.ok
        assert "8.19e-03" in verdict.detail

    def test_an_unchanged_key_does_not_run_again(self, model: Path) -> None:
        asker = Asker(_embed_answers(REFERENCE))
        results = CanaryResults()
        first = canary.check(FAKE, WorkerRole.EMBED, model, RoleTarget.CPU, asker, results)
        again = canary.check(FAKE, WorkerRole.EMBED, model, RoleTarget.CPU, asker, results)
        assert (first, len(asker.runs)) == (again, 2)

    @pytest.mark.parametrize(
        "change",
        ["file", "device", "role"],
    )
    def test_a_changed_key_runs_again(self, model: Path, change: str) -> None:
        asker = Asker(_embed_answers(REFERENCE))
        results = CanaryResults()
        canary.check(FAKE, WorkerRole.EMBED, model, RoleTarget.CPU, asker, results)
        role, target = WorkerRole.EMBED, RoleTarget.CPU
        if change == "file":
            model.write_bytes(b"GGUF" + b"y" * 65)
        elif change == "device":
            target = RoleTarget.NPU
        else:
            role = WorkerRole.RERANK
            asker.answers = {EngineName.LLAMA: [SCORES], FAKE.name: [SCORES]}
        canary.check(FAKE, role, model, target, asker, results)
        assert len(asker.runs) == 4

    def test_a_missing_model_file_fails_without_a_run(self, tmp_path: Path) -> None:
        asker = Asker(_embed_answers(REFERENCE))
        verdict = canary.check(
            FAKE, WorkerRole.EMBED, tmp_path / "gone.gguf", RoleTarget.CPU, asker, CanaryResults()
        )
        assert (verdict.ok, verdict.detail, asker.runs) == (
            False,
            "the model file was not found",
            [],
        )

    def test_an_engine_that_is_not_installed_fails(
        self, model: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def _absent(self: OpenvinoAdapter) -> Path:
            raise ProviderError("The OpenVINO engine is not installed.")

        monkeypatch.setattr(OpenvinoAdapter, "binary", _absent)
        asker = Asker({})
        verdict = canary.check(
            OPENVINO, WorkerRole.EMBED, model, RoleTarget.CPU, asker, CanaryResults()
        )
        assert not verdict.ok
        assert "The OpenVINO engine is not installed." in verdict.detail
        assert asker.runs == []

    def test_an_engine_that_does_not_answer_fails_with_its_reason(self, model: Path) -> None:
        asker = Asker(_embed_answers(CanaryUnansweredError("the engine failed a request: 500")))
        verdict = canary.check(
            FAKE, WorkerRole.EMBED, model, RoleTarget.CPU, asker, CanaryResults()
        )
        assert verdict == CanaryVerdict(False, "the engine failed a request: 500")

    def test_a_reference_that_does_not_answer_is_named_as_the_reference(self, model: Path) -> None:
        asker = Asker({EngineName.LLAMA: CanaryUnansweredError("stopped"), FAKE.name: REFERENCE})
        verdict = canary.check(
            FAKE, WorkerRole.EMBED, model, RoleTarget.CPU, asker, CanaryResults()
        )
        assert verdict == CanaryVerdict(False, "llama.cpp could not answer the canary: stopped")
        assert [r[0] for r in asker.runs] == [EngineName.LLAMA]

    def test_a_rerank_that_keeps_every_order_passes(self, model: Path) -> None:
        asker = Asker({EngineName.LLAMA: [SCORES, SCORES], FAKE.name: [SCORES, list(SCORES)]})
        verdict = canary.check(
            FAKE, WorkerRole.RERANK, model, RoleTarget.CPU, asker, CanaryResults()
        )
        assert verdict.ok

    def test_a_rerank_set_that_swaps_an_order_fails_the_role(self, model: Path) -> None:
        swapped = [0.7, 0.9, 0.4, 0.1, 0.05]
        asker = Asker({EngineName.LLAMA: [SCORES, SCORES], FAKE.name: [SCORES, swapped]})
        verdict = canary.check(
            FAKE, WorkerRole.RERANK, model, RoleTarget.CPU, asker, CanaryResults()
        )
        assert not verdict.ok
        assert "swaps 1 pairs" in verdict.detail

    def test_the_default_store_and_asker_serve_a_check_with_no_arguments(
        self, model: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        asker = Asker(_embed_answers(REFERENCE))
        monkeypatch.setattr(canary_serve, "ask", asker)
        monkeypatch.setattr(canary, "RESULTS", CanaryResults())
        assert canary.check(FAKE, WorkerRole.EMBED, model, RoleTarget.CPU).ok
        assert len(asker.runs) == 2


class TestRequirePass:
    def test_a_served_role_never_runs_the_canary(self, model: Path) -> None:
        asker = Asker({})
        canary.require_pass(OPENVINO, WorkerRole.CHAT, model, RoleTarget.CPU, asker)
        canary.require_pass(LLAMA, WorkerRole.EMBED, model, RoleTarget.CPU, asker)
        assert asker.runs == []

    def test_an_engine_that_is_not_gated_for_the_role_never_runs_it(self, model: Path) -> None:
        asker = Asker({})
        canary.require_pass(OPENVINO, WorkerRole.VISION, model, RoleTarget.CPU, asker)
        assert asker.runs == []

    def test_a_pass_returns(self, model: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        _openvino_installed(monkeypatch, model)
        asker = Asker({EngineName.LLAMA: REFERENCE, EngineName.OPENVINO: REFERENCE})
        results = CanaryResults()
        canary.require_pass(OPENVINO, WorkerRole.EMBED, model, RoleTarget.CPU, asker, results)
        assert len(asker.runs) == 2

    def test_a_fail_refuses_with_the_reason_and_the_engine_to_choose(
        self, model: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _openvino_installed(monkeypatch, model)
        asker = Asker({EngineName.LLAMA: REFERENCE, EngineName.OPENVINO: _with_one_turned(8.19e-3)})
        with pytest.raises(ProviderError) as refused:
            canary.require_pass(
                OPENVINO, WorkerRole.EMBED, model, RoleTarget.CPU, asker, CanaryResults()
            )
        assert str(refused.value) == (
            "Engine openvino is refused for embed: the largest distance from llama.cpp is "
            "8.19e-03 and the limit is 2.50e-03. Choose llama.cpp for this role."
        )


def _openvino_installed(monkeypatch: pytest.MonkeyPatch, binary: Path) -> None:
    monkeypatch.setattr(OpenvinoAdapter, "binary", lambda self: binary)


class TestOpenvinoRoleSpec:
    def test_chat_keeps_its_spec(self) -> None:
        assert OPENVINO.role_spec(WorkerRole.CHAT, None, None).role is WorkerRole.CHAT

    def test_embed_takes_the_llama_embed_spec(self) -> None:
        assert OPENVINO.role_spec(WorkerRole.EMBED, None, None) == LLAMA.role_spec(
            WorkerRole.EMBED, None, None
        )

    def test_a_cross_encoder_rerank_takes_the_llama_rerank_spec(self) -> None:
        got = OPENVINO.role_spec(WorkerRole.RERANK, RerankMode.CROSS_ENCODER, None)
        assert got == LLAMA.role_spec(WorkerRole.RERANK, RerankMode.CROSS_ENCODER, None)

    def test_an_llm_reranker_is_refused(self) -> None:
        with pytest.raises(ProviderError, match="does not serve rerank"):
            OPENVINO.role_spec(WorkerRole.RERANK, RerankMode.LLM, None)

    def test_vision_is_refused(self) -> None:
        with pytest.raises(ProviderError, match="does not serve vision"):
            OPENVINO.role_spec(WorkerRole.VISION, None, None)


class _Proc:
    """A server process that is up until it is stopped."""

    def __init__(self, exits: bool = False, stubborn: bool = False) -> None:
        self.exits = exits
        self.stubborn = stubborn
        self.events: list[str] = []

    def poll(self) -> int | None:
        return 1 if self.exits else None

    def terminate(self) -> None:
        self.events.append("terminate")

    def kill(self) -> None:
        self.events.append("kill")

    def wait(self, timeout: float | None = None) -> int:
        if self.stubborn and timeout is not None:
            raise subprocess.TimeoutExpired("server", timeout)
        self.events.append("wait")
        return 0


@pytest.fixture
def served(monkeypatch: pytest.MonkeyPatch) -> Iterator[dict[str, Any]]:
    """Point the runner at an in-process fake engine instead of a spawned server."""
    state: dict[str, Any] = {"proc": _Proc(), "argv": None}
    with FakeEngine(Behaviour(dim=DIM)) as engine:
        state["engine"] = engine
        monkeypatch.setattr(canary_serve, "_free_port", lambda: int(engine.url.rsplit(":", 1)[1]))

        def _spawn(argv: list[str], **kwargs: Any) -> _Proc:
            state["argv"], state["kwargs"] = argv, kwargs
            return state["proc"]

        monkeypatch.setattr(canary_serve, "spawn_bound_child", _spawn)
        yield state


class TestAsk:
    def test_embed_asks_each_canary_text_and_returns_one_vector_each(
        self, served: dict[str, Any], model: Path
    ) -> None:
        vectors = canary_serve.ask(FAKE, WorkerRole.EMBED, model, RoleTarget.CPU)
        assert [len(v) for v in vectors] == [DIM] * len(CANARY_TEXTS)
        assert served["engine"].seen[-len(CANARY_TEXTS) :] == ["POST /v1/embeddings"] * len(
            CANARY_TEXTS
        )

    def test_rerank_returns_the_scores_of_each_set_in_candidate_order(
        self, served: dict[str, Any], model: Path
    ) -> None:
        sets = canary_serve.ask(FAKE, WorkerRole.RERANK, model, RoleTarget.CPU)
        assert [len(s) for s in sets] == [len(docs) for _, docs in canary_serve.RERANK_SETS]
        assert len(sets) == len(canary_serve.RERANK_SETS)
        assert sets[0][0] > sets[0][2]

    def test_the_server_starts_on_the_model_file_with_a_port_and_stops(
        self, served: dict[str, Any], model: Path
    ) -> None:
        canary_serve.ask(FAKE, WorkerRole.EMBED, model, RoleTarget.CPU)
        argv = served["argv"]
        assert str(model) in argv
        assert argv[-2:] == ["--port", served["engine"].url.rsplit(":", 1)[1]]
        assert served["proc"].events == ["terminate", "wait"]

    def test_a_gpu_target_offers_every_layer_and_the_cpu_none(
        self, served: dict[str, Any], model: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        layers: list[int] = []
        real = FAKE.launch_argv

        def _spy(spec: Any, request: Any) -> list[str]:
            layers.append(request.n_gpu_layers)
            return real(spec, request)

        monkeypatch.setattr(type(FAKE), "launch_argv", lambda _self, spec, req: _spy(spec, req))
        canary_serve.ask(FAKE, WorkerRole.EMBED, model, RoleTarget.CPU)
        canary_serve.ask(FAKE, WorkerRole.EMBED, model, RoleTarget.GPU)
        assert layers == [0, canary_serve._ALL_LAYERS]

    def test_the_environment_of_the_engine_reaches_the_child(
        self, served: dict[str, Any], model: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(type(FAKE), "runtime_env", lambda self, binary: {"CANARY_PROBE": "1"})
        canary_serve.ask(FAKE, WorkerRole.EMBED, model, RoleTarget.CPU)
        env = served["kwargs"]["env"]
        assert env["CANARY_PROBE"] == "1"
        assert env["PATH"] == os.environ["PATH"]

    def test_a_server_that_ignores_terminate_is_killed(
        self, served: dict[str, Any], model: Path
    ) -> None:
        served["proc"] = _Proc(stubborn=True)
        canary_serve.ask(FAKE, WorkerRole.EMBED, model, RoleTarget.CPU)
        assert served["proc"].events == ["terminate", "kill", "wait"]

    def test_a_server_that_exits_while_loading_is_a_fault(
        self, served: dict[str, Any], model: Path
    ) -> None:
        served["proc"] = _Proc(exits=True)
        with pytest.raises(CanaryUnansweredError, match="stopped while it loaded"):
            canary_serve.ask(FAKE, WorkerRole.EMBED, model, RoleTarget.CPU)
        assert served["proc"].events == ["terminate", "wait"]

    def test_a_server_that_never_answers_health_is_a_fault(
        self, served: dict[str, Any], model: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(canary_serve, "_READY_TIMEOUT_S", 0.0)
        with pytest.raises(CanaryUnansweredError, match="did not become ready"):
            canary_serve.ask(FAKE, WorkerRole.EMBED, model, RoleTarget.CPU)

    def test_a_server_that_answers_health_late_is_waited_for(
        self, served: dict[str, Any], model: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        calls: list[int] = []
        real_get = httpx.get

        def _get(url: str, **kw: Any) -> httpx.Response:
            calls.append(1)
            if len(calls) == 1:
                raise httpx.ConnectError("not yet")
            return real_get(url, **kw)

        monkeypatch.setattr(canary_serve.httpx, "get", _get)
        monkeypatch.setattr(canary_serve, "_READY_POLL_S", 0.01)
        assert canary_serve.ask(FAKE, WorkerRole.EMBED, model, RoleTarget.CPU)
        assert len(calls) == 2

    def test_a_server_that_cannot_start_is_a_fault(
        self, served: dict[str, Any], model: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def _refuse(argv: list[str], **kwargs: Any) -> _Proc:
            raise FileNotFoundError("no server")

        monkeypatch.setattr(canary_serve, "spawn_bound_child", _refuse)
        with pytest.raises(CanaryUnansweredError, match="cannot start: no server"):
            canary_serve.ask(FAKE, WorkerRole.EMBED, model, RoleTarget.CPU)

    def test_an_engine_that_fails_a_request_is_a_fault(
        self, model: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        with FakeEngine(Behaviour(embed="404")) as engine:
            monkeypatch.setattr(
                canary_serve, "_free_port", lambda: int(engine.url.rsplit(":", 1)[1])
            )
            monkeypatch.setattr(canary_serve, "spawn_bound_child", lambda argv, **kw: _Proc())
            with pytest.raises(CanaryUnansweredError, match="failed a request"):
                canary_serve.ask(FAKE, WorkerRole.EMBED, model, RoleTarget.CPU)

    def test_an_answer_that_cannot_be_read_is_a_fault(
        self, served: dict[str, Any], model: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(canary_serve, "_post", lambda url, path, body: {"data": []})
        with pytest.raises(CanaryUnansweredError, match="cannot be read"):
            canary_serve.ask(FAKE, WorkerRole.EMBED, model, RoleTarget.CPU)

    def test_a_reply_that_is_not_json_is_a_fault(
        self, served: dict[str, Any], model: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(
            canary_serve.httpx,
            "post",
            lambda *a, **k: httpx.Response(
                200, content=b"not json", request=httpx.Request("POST", "http://x")
            ),
        )
        with pytest.raises(CanaryUnansweredError, match="failed a request"):
            canary_serve.ask(FAKE, WorkerRole.EMBED, model, RoleTarget.CPU)

    def test_a_free_port_is_a_bound_local_port(self) -> None:
        port = canary_serve._free_port()
        assert 0 < port < 65536
