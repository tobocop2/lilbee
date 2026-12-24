"""The canary that an engine passes before it serves embed or rerank on a model file."""

from __future__ import annotations

import math
import os
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest

from lilbee.data.store.canary import CANARY_TEXTS
from lilbee.providers.base import ProviderError
from lilbee.providers.fleet.engine_key import KeyOption, auth_headers
from lilbee.providers.fleet.engines import canary, canary_serve
from lilbee.providers.fleet.engines.base import (
    GATED_ROLES,
    EngineName,
    LaunchRequest,
    gates,
    serves,
)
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
from tests._engine_key import KEY
from tests.conformance.fake_adapter import FAKE, FakeAdapter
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

    def test_a_distance_at_the_limit_passes(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(canary, "canary_distance", lambda *_a: ENGINE_CANARY_MAX_DISTANCE)
        assert embed_verdict(REFERENCE, [list(v) for v in REFERENCE]).ok

    def test_a_distance_just_over_the_limit_fails(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(
            canary, "canary_distance", lambda *_a: ENGINE_CANARY_MAX_DISTANCE * 1.01
        )
        assert not embed_verdict(REFERENCE, [list(v) for v in REFERENCE]).ok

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

    def test_a_swap_of_a_pair_at_the_gap_floor_passes(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(canary, "RERANK_GAP_FLOOR", 0.25)
        assert rerank_verdict([1.0, 0.75], [0.75, 1.0]).ok

    def test_a_swap_of_a_pair_past_the_gap_floor_fails(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(canary, "RERANK_GAP_FLOOR", 0.25)
        assert not rerank_verdict([1.0, 0.5], [0.5, 1.0]).ok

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
        assert dict(GATED_ROLES) == {
            EngineName.OPENVINO: frozenset({WorkerRole.EMBED, WorkerRole.RERANK})
        }
        assert [r for r in WorkerRole if gates("openvino", r)] == [
            WorkerRole.EMBED,
            WorkerRole.RERANK,
        ]

    def test_its_served_roles_stay_chat(self) -> None:
        assert OPENVINO.served_roles == {WorkerRole.CHAT}

    def test_serves_counts_a_served_role_and_a_gated_one(self) -> None:
        assert serves(OPENVINO, WorkerRole.CHAT)
        assert serves(OPENVINO, WorkerRole.EMBED)
        assert not serves(OPENVINO, WorkerRole.VISION)
        assert serves(LLAMA, WorkerRole.EMBED)

    def test_the_other_engines_are_not_gated(self) -> None:
        others = [n for n in EngineName if n is not EngineName.OPENVINO]
        assert others
        assert not any(gates(n, r) for n in others for r in WorkerRole)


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
        self.models: list[Path] = []

    def __call__(self, adapter: Any, role: WorkerRole, model: Path, target: RoleTarget) -> Any:
        self.runs.append((adapter.name, role, target))
        self.models.append(model)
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

    def test_each_engine_gets_the_model_file_it_was_asked_about(self, model: Path) -> None:
        asker = Asker(_embed_answers(REFERENCE))
        canary.check(FAKE, WorkerRole.EMBED, model, RoleTarget.CPU, asker, CanaryResults())
        assert asker.models == [model, model]

    def test_a_changed_engine_name_runs_again(self, model: Path) -> None:
        other = type("OtherFake", (FakeAdapter,), {"name": "other-fake"})()
        asker = Asker({**_embed_answers(REFERENCE), other.name: REFERENCE})
        results = CanaryResults()
        canary.check(FAKE, WorkerRole.EMBED, model, RoleTarget.CPU, asker, results)
        canary.check(other, WorkerRole.EMBED, model, RoleTarget.CPU, asker, results)
        assert [r[0] for r in asker.runs] == [
            EngineName.LLAMA,
            FAKE.name,
            EngineName.LLAMA,
            "other-fake",
        ]

    def test_a_changed_engine_build_runs_again(
        self, model: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        asker = Asker(_embed_answers(REFERENCE))
        results = CanaryResults()
        canary.check(FAKE, WorkerRole.EMBED, model, RoleTarget.CPU, asker, results)
        monkeypatch.setattr(type(FAKE), "identity", lambda _self, _binary: "fake-engine@2")
        canary.check(FAKE, WorkerRole.EMBED, model, RoleTarget.CPU, asker, results)
        assert len(asker.runs) == 4

    def test_the_same_file_at_another_path_runs_again(self, model: Path, tmp_path: Path) -> None:
        copy = tmp_path / "copy.gguf"
        copy.write_bytes(model.read_bytes())
        os.utime(copy, ns=(model.stat().st_atime_ns, model.stat().st_mtime_ns))
        asker = Asker(_embed_answers(REFERENCE))
        results = CanaryResults()
        canary.check(FAKE, WorkerRole.EMBED, model, RoleTarget.CPU, asker, results)
        canary.check(FAKE, WorkerRole.EMBED, copy, RoleTarget.CPU, asker, results)
        assert asker.models == [model, model, copy, copy]

    def test_a_file_of_another_size_with_the_same_time_runs_again(self, model: Path) -> None:
        asker = Asker(_embed_answers(REFERENCE))
        results = CanaryResults()
        canary.check(FAKE, WorkerRole.EMBED, model, RoleTarget.CPU, asker, results)
        before = model.stat()
        model.write_bytes(b"GGUF" + b"y" * 65)
        os.utime(model, ns=(before.st_atime_ns, before.st_mtime_ns))
        assert model.stat().st_size != before.st_size
        assert model.stat().st_mtime_ns == before.st_mtime_ns
        canary.check(FAKE, WorkerRole.EMBED, model, RoleTarget.CPU, asker, results)
        assert len(asker.runs) == 4

    def test_a_file_of_the_same_size_with_another_time_runs_again(self, model: Path) -> None:
        asker = Asker(_embed_answers(REFERENCE))
        results = CanaryResults()
        canary.check(FAKE, WorkerRole.EMBED, model, RoleTarget.CPU, asker, results)
        before = model.stat()
        os.utime(model, ns=(before.st_atime_ns, before.st_mtime_ns + 1_000_000_000))
        assert model.stat().st_size == before.st_size
        canary.check(FAKE, WorkerRole.EMBED, model, RoleTarget.CPU, asker, results)
        assert len(asker.runs) == 4

    def test_a_changed_tolerance_runs_again(
        self, model: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        asker = Asker(_embed_answers(REFERENCE))
        results = CanaryResults()
        canary.check(FAKE, WorkerRole.EMBED, model, RoleTarget.CPU, asker, results)
        monkeypatch.setattr(canary, "ENGINE_CANARY_MAX_DISTANCE", 1e-3)
        canary.check(FAKE, WorkerRole.EMBED, model, RoleTarget.CPU, asker, results)
        assert len(asker.runs) == 4

    def test_the_result_goes_to_the_store_that_is_given(
        self, model: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        process_wide = CanaryResults()
        monkeypatch.setattr(canary, "RESULTS", process_wide)
        given = CanaryResults()
        canary.check(
            FAKE, WorkerRole.EMBED, model, RoleTarget.CPU, Asker(_embed_answers(REFERENCE)), given
        )
        assert (len(given._kept), len(process_wide._kept)) == (1, 0)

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

    def test_the_result_goes_to_the_store_that_is_given(
        self, model: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _openvino_installed(monkeypatch, model)
        process_wide = CanaryResults()
        monkeypatch.setattr(canary, "RESULTS", process_wide)
        given = CanaryResults()
        asker = Asker({EngineName.LLAMA: REFERENCE, EngineName.OPENVINO: REFERENCE})
        canary.require_pass(OPENVINO, WorkerRole.EMBED, model, RoleTarget.CPU, asker, given)
        assert (len(given._kept), len(process_wide._kept)) == (1, 0)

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
    monkeypatch.setattr(OpenvinoAdapter, "_installed_tool", lambda self: binary)


class TestOpenvinoRoleSpec:
    def test_chat_keeps_its_spec(self) -> None:
        assert OPENVINO.role_spec(WorkerRole.CHAT, None, None).role is WorkerRole.CHAT

    def test_embed_takes_the_llama_embed_spec(self) -> None:
        assert OPENVINO.role_spec(WorkerRole.EMBED, None, None) == LLAMA.role_spec(
            WorkerRole.EMBED, None, None
        )

    def test_embed_with_model_metadata_takes_the_llama_spec_for_that_metadata(self) -> None:
        meta = {"pooling_type": "2"}
        got = OPENVINO.role_spec(WorkerRole.EMBED, None, meta)
        assert got == LLAMA.role_spec(WorkerRole.EMBED, None, meta)
        assert got != LLAMA.role_spec(WorkerRole.EMBED, None, None)
        assert got.extra_args[-2:] == ("--pooling", "cls")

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
        self.pid = 4321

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

    def test_each_run_gives_its_server_a_new_key_and_sends_it(
        self, served: dict[str, Any], model: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        sent: list[str] = []
        real = httpx.post

        def _post(url: str, **kwargs: Any) -> httpx.Response:
            sent.append(kwargs["headers"]["Authorization"])
            return real(url, **kwargs)

        monkeypatch.setattr(canary_serve.httpx, "post", _post)
        monkeypatch.setattr(type(FAKE), "key_option", KeyOption(env="ENGINE_KEY"))
        keys: list[str] = []
        for _run in range(2):
            canary_serve.ask(FAKE, WorkerRole.EMBED, model, RoleTarget.CPU)
            keys.append(served["kwargs"]["env"]["ENGINE_KEY"])
            assert not any(keys[-1] in word for word in served["argv"])
        assert len(set(keys)) == 2
        assert sent == [f"Bearer {key}" for key in keys for _text in CANARY_TEXTS]

    def test_a_server_that_reads_the_key_from_a_file_gets_one_that_goes_with_the_run(
        self, served: dict[str, Any], model: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        files: list[tuple[Path, str]] = []
        spawn = canary_serve.spawn_bound_child

        def _spawn(argv: list[str], **kwargs: Any) -> Any:
            path = Path(argv[argv.index("--api-key-file") + 1])
            files.append((path, path.read_text(encoding="utf-8")))
            if sys.platform != "win32":
                assert path.stat().st_mode & 0o777 == 0o600
            return spawn(argv, **kwargs)

        monkeypatch.setattr(canary_serve, "spawn_bound_child", _spawn)
        monkeypatch.setattr(type(FAKE), "key_option", KeyOption(flag="--api-key-file"))
        canary_serve.ask(FAKE, WorkerRole.EMBED, model, RoleTarget.CPU)
        ((path, key),) = files
        assert key
        assert not any(key in word for word in served["argv"])
        assert not path.parent.exists()

    def test_the_stopped_server_releases_its_death_pipe(
        self, served: dict[str, Any], model: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        released: list[tuple[int, list[str]]] = []
        monkeypatch.setattr(
            canary_serve,
            "release_death_pipe",
            lambda pid: released.append((pid, list(served["proc"].events))),
        )
        canary_serve.ask(FAKE, WorkerRole.EMBED, model, RoleTarget.CPU)
        assert released == [(4321, ["terminate", "wait"])]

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
        calls: list[str] = []

        def _get(url: str, **kw: Any) -> httpx.Response:
            calls.append(url)
            if len(calls) == 1:
                raise httpx.ConnectError("not yet")
            return httpx.Response(httpx.codes.OK)

        monkeypatch.setattr(canary_serve.httpx, "get", _get)
        monkeypatch.setattr(canary_serve, "_READY_POLL_S", 0.01)
        vectors = canary_serve.ask(FAKE, WorkerRole.EMBED, model, RoleTarget.CPU)
        assert calls == [served["engine"].url + "/health"] * 2
        assert len(vectors) == len(CANARY_TEXTS)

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

    def test_the_launch_request_names_the_model_one_slot_no_devices_and_the_target(
        self, served: dict[str, Any], model: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        seen: list[LaunchRequest] = []
        real = type(FAKE).launch_argv

        def _spy(adapter: Any, spec: Any, request: LaunchRequest) -> list[str]:
            seen.append(request)
            return real(adapter, spec, request)

        monkeypatch.setattr(type(FAKE), "launch_argv", _spy)
        canary_serve.ask(FAKE, WorkerRole.EMBED, model, RoleTarget.GPU)
        (request,) = seen
        assert request.binary == FAKE.binary()
        assert request.model_path == model
        assert request.devices == ()
        assert request.slots == 1
        assert request.ctx_per_slot == canary_serve._CTX
        assert request.n_gpu_layers == canary_serve._ALL_LAYERS
        assert request.target is RoleTarget.GPU

    def test_a_cpu_target_reaches_the_launch_request_with_no_gpu_layers(
        self, served: dict[str, Any], model: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        seen: list[LaunchRequest] = []
        real = type(FAKE).launch_argv

        def _spy(adapter: Any, spec: Any, request: LaunchRequest) -> list[str]:
            seen.append(request)
            return real(adapter, spec, request)

        monkeypatch.setattr(type(FAKE), "launch_argv", _spy)
        canary_serve.ask(FAKE, WorkerRole.EMBED, model, RoleTarget.CPU)
        (request,) = seen
        assert request.target is RoleTarget.CPU
        assert request.n_gpu_layers == 0

    @pytest.mark.parametrize("role", [WorkerRole.EMBED, WorkerRole.RERANK])
    def test_the_role_spec_is_asked_for_the_role_the_mode_and_the_model_meta(
        self, served: dict[str, Any], model: Path, monkeypatch: pytest.MonkeyPatch, role: WorkerRole
    ) -> None:
        asked: list[tuple[Any, ...]] = []
        real = type(FAKE).role_spec

        def _spy(adapter: Any, *args: Any) -> Any:
            asked.append(args)
            return real(adapter, *args)

        monkeypatch.setattr(type(FAKE), "role_spec", _spy)
        monkeypatch.setattr(
            type(FAKE), "model_meta", lambda _self, path: {"read_from": path.as_posix()}
        )
        canary_serve.ask(FAKE, role, model, RoleTarget.CPU)
        assert asked == [(role, RerankMode.CROSS_ENCODER, {"read_from": model.as_posix()})]

    def test_the_runtime_environment_is_asked_for_the_binary_of_the_engine(
        self, served: dict[str, Any], model: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        asked: list[Path] = []

        def _env(_self: Any, binary: Path) -> dict[str, str]:
            asked.append(binary)
            return {}

        monkeypatch.setattr(type(FAKE), "runtime_env", _env)
        canary_serve.ask(FAKE, WorkerRole.EMBED, model, RoleTarget.CPU)
        assert asked == [FAKE.binary()]

    def test_the_health_check_has_a_short_timeout(
        self, served: dict[str, Any], model: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        timeouts: list[Any] = []
        real_get = httpx.get

        def _get(url: str, **kw: Any) -> httpx.Response:
            timeouts.append(kw.get("timeout", "missing"))
            return real_get(url, **kw)

        monkeypatch.setattr(canary_serve.httpx, "get", _get)
        canary_serve.ask(FAKE, WorkerRole.EMBED, model, RoleTarget.CPU)
        assert timeouts == [1.0]

    def test_a_request_has_a_long_timeout_and_sends_its_body_as_json(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        sent: dict[str, Any] = {}

        def _post(url: str, **kw: Any) -> httpx.Response:
            sent.update(kw, url=url)
            return httpx.Response(200, json={"ok": 1}, request=httpx.Request("POST", "http://x"))

        monkeypatch.setattr(canary_serve.httpx, "post", _post)
        assert canary_serve._post(canary_serve._Server("http://h:1", KEY), "/p", {"a": 1}) == {
            "ok": 1
        }
        assert sent == {
            "url": "http://h:1/p",
            "json": {"a": 1},
            "headers": auth_headers(KEY),
            "timeout": 600.0,
            "trust_env": False,
        }

    def test_each_embed_request_names_the_text_and_the_placeholder_model(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        bodies: list[Any] = []

        def _post(url: str, path: str, body: dict[str, Any]) -> Any:
            bodies.append((path, body))
            return {"data": [{"embedding": [1, 2]}]}

        monkeypatch.setattr(canary_serve, "_post", _post)
        assert canary_serve._embed("http://h:1") == [[1.0, 2.0]] * len(CANARY_TEXTS)
        assert bodies == [
            ("/v1/embeddings", {"input": text, "model": "canary"}) for text in CANARY_TEXTS
        ]

    def test_each_rerank_request_names_the_query_the_documents_and_the_placeholder_model(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        bodies: list[Any] = []

        def _post(url: str, path: str, body: dict[str, Any]) -> Any:
            bodies.append((path, body))
            return {"results": [{"index": 1, "relevance_score": 0.5}]}

        monkeypatch.setattr(canary_serve, "_post", _post)
        sets = canary_serve._rerank("http://h:1")
        assert bodies == [
            ("/v1/rerank", {"query": query, "documents": list(docs), "model": "canary"})
            for query, docs in canary_serve.RERANK_SETS
        ]
        assert sets == [
            [0.0, 0.5, *[0.0] * (len(docs) - 2)] for _, docs in canary_serve.RERANK_SETS
        ]

    def test_a_free_port_is_a_bound_local_port(self) -> None:
        port = canary_serve._free_port()
        assert 0 < port < 65536
