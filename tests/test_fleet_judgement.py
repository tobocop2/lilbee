"""Tests for providers.fleet.judgement: the planner's answer for a candidate model."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from lilbee.core.config import cfg
from lilbee.core.config.context import active_config
from lilbee.providers.fleet import judgement
from lilbee.providers.fleet.engines.llama import LLAMA
from lilbee.providers.fleet.judgement import judge_file
from lilbee.providers.roles import WorkerRole

_CHAT = WorkerRole.CHAT
_FILE = "/data/x.standin"
_ENGINES = {role: LLAMA for role in WorkerRole}


def _plan(
    *,
    served: bool = True,
    unplaceable: str = "",
    unlaunched: str = "",
    tight: bool = False,
    size_known: bool = True,
    installed: bool = True,
) -> SimpleNamespace:
    return SimpleNamespace(
        instances=(SimpleNamespace(role=_CHAT),) if served else (),
        unplaceable_reasons={_CHAT: unplaceable} if unplaceable else {},
        unlaunched_roles={_CHAT: unlaunched} if unlaunched else {},
        tight_roles={_CHAT: 1} if tight else {},
        size_unknown_roles=() if size_known else (_CHAT,),
        skipped_not_installed={} if installed else {_CHAT: _FILE},
        devices=(SimpleNamespace(total_bytes=3), SimpleNamespace(total_bytes=4)),
    )


def _planner_returns(monkeypatch: pytest.MonkeyPatch, plan: SimpleNamespace) -> list[str]:
    seen: list[str] = []

    def _resolve(placement: object, *, engines: object) -> SimpleNamespace:
        seen.append(active_config().chat_model)
        return plan

    monkeypatch.setattr(judgement, "resolve_placement_plan", _resolve)
    return seen


def test_the_planner_sees_the_candidate_and_the_config_stays(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    before = cfg.chat_model
    seen = _planner_returns(monkeypatch, _plan())
    answer = judge_file(_FILE, _CHAT, engines=_ENGINES)
    assert seen == [_FILE]
    assert active_config().chat_model == before
    assert answer is not None and answer.served and not answer.tight


def test_a_tight_plan_is_tight(monkeypatch: pytest.MonkeyPatch) -> None:
    _planner_returns(monkeypatch, _plan(tight=True))
    answer = judge_file(_FILE, _CHAT, engines=_ENGINES)
    assert answer is not None and answer.served and answer.tight


@pytest.mark.parametrize(
    "plan",
    [
        _plan(served=False, unplaceable="no room"),
        _plan(unlaunched="window too small"),
    ],
    ids=["unplaceable", "unlaunched"],
)
def test_a_refusal_carries_the_planner_reason(
    monkeypatch: pytest.MonkeyPatch, plan: SimpleNamespace
) -> None:
    _planner_returns(monkeypatch, plan)
    answer = judge_file(_FILE, _CHAT, engines=_ENGINES)
    assert answer is not None and not answer.served
    assert answer.reason in ("no room", "window too small")


def test_a_role_that_the_plan_leaves_out_is_refused_with_the_cause(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    asked: list[tuple[object, ...]] = []

    def _reason(role: WorkerRole, ref: str, total_vram: int, *, engine: object) -> str:
        asked.append((role, ref, total_vram, engine))
        return "more memory than this computer has"

    monkeypatch.setattr(judgement, "role_unplaceable_reason", _reason)
    _planner_returns(monkeypatch, _plan(served=False))

    answer = judge_file(_FILE, _CHAT, engines=_ENGINES)

    assert answer == judgement.Judgement(served=False, reason="more memory than this computer has")
    assert asked == [(_CHAT, _FILE, 7, LLAMA)]


def test_a_role_without_an_engine_is_no_judgement(monkeypatch: pytest.MonkeyPatch) -> None:
    _planner_returns(monkeypatch, _plan(served=False))
    assert judge_file(_FILE, _CHAT, engines={}) is None


@pytest.mark.parametrize(
    "plan",
    [_plan(served=False, installed=False), _plan(size_known=False)],
    ids=["not-installed", "unknown-size"],
)
def test_no_answer_from_the_planner_is_no_judgement(
    monkeypatch: pytest.MonkeyPatch, plan: SimpleNamespace
) -> None:
    _planner_returns(monkeypatch, plan)
    assert judge_file(_FILE, _CHAT, engines=_ENGINES) is None


def test_a_failing_planner_is_no_judgement(monkeypatch: pytest.MonkeyPatch) -> None:
    def _boom(placement: object, *, engines: object) -> None:
        raise OSError("broken header")

    monkeypatch.setattr(judgement, "resolve_placement_plan", _boom)
    assert judge_file(_FILE, _CHAT, engines=_ENGINES) is None


def test_the_candidate_takes_the_place_of_its_own_role_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(cfg, "chat_model", "org/chat/chat.gguf")
    seen: list[tuple[str, str]] = []

    def _resolve(placement: object, *, engines: object) -> SimpleNamespace:
        seen.append((active_config().chat_model, active_config().embedding_model))
        return _plan()

    monkeypatch.setattr(judgement, "resolve_placement_plan", _resolve)

    judge_file("org/embed/embed.gguf", WorkerRole.EMBED, engines=_ENGINES)
    assert seen == [("org/chat/chat.gguf", "org/embed/embed.gguf")]
