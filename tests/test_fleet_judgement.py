"""Tests for providers.fleet.judgement: the planner's answer for a candidate model."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from lilbee.core.config import cfg
from lilbee.core.config.context import active_config
from lilbee.providers.fleet import judgement
from lilbee.providers.fleet.judgement import judge_file
from lilbee.providers.roles import WorkerRole

_CHAT = WorkerRole.CHAT
_FILE = "/data/x.standin"


def _plan(
    *,
    served: bool = True,
    unplaceable: str = "",
    unlaunched: str = "",
    tight: bool = False,
    size_known: bool = True,
) -> SimpleNamespace:
    return SimpleNamespace(
        instances=(SimpleNamespace(role=_CHAT),) if served else (),
        unplaceable_reasons={_CHAT: unplaceable} if unplaceable else {},
        unlaunched_roles={_CHAT: unlaunched} if unlaunched else {},
        tight_roles={_CHAT: 1} if tight else {},
        size_unknown_roles=() if size_known else (_CHAT,),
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
    answer = judge_file(_FILE, _CHAT, engines={})
    assert seen == [_FILE]
    assert active_config().chat_model == before
    assert answer is not None and answer.served and not answer.tight


def test_a_tight_plan_is_tight(monkeypatch: pytest.MonkeyPatch) -> None:
    _planner_returns(monkeypatch, _plan(tight=True))
    answer = judge_file(_FILE, _CHAT, engines={})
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
    answer = judge_file(_FILE, _CHAT, engines={})
    assert answer is not None and not answer.served
    assert answer.reason in ("no room", "window too small")


@pytest.mark.parametrize(
    "plan", [_plan(served=False), _plan(size_known=False)], ids=["no-answer", "unknown-size"]
)
def test_no_answer_from_the_planner_is_no_judgement(
    monkeypatch: pytest.MonkeyPatch, plan: SimpleNamespace
) -> None:
    _planner_returns(monkeypatch, plan)
    assert judge_file(_FILE, _CHAT, engines={}) is None


def test_a_failing_planner_is_no_judgement(monkeypatch: pytest.MonkeyPatch) -> None:
    def _boom(placement: object, *, engines: object) -> None:
        raise OSError("broken header")

    monkeypatch.setattr(judgement, "resolve_placement_plan", _boom)
    assert judge_file(_FILE, _CHAT, engines={}) is None


def test_the_candidate_takes_the_place_of_its_own_role_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(cfg, "chat_model", "org/chat/chat.gguf")
    seen: list[tuple[str, str]] = []

    def _resolve(placement: object, *, engines: object) -> SimpleNamespace:
        seen.append((active_config().chat_model, active_config().embedding_model))
        return _plan()

    monkeypatch.setattr(judgement, "resolve_placement_plan", _resolve)

    assert judge_file("org/embed/embed.gguf", WorkerRole.EMBED, engines={}) is None
    assert seen == [("org/chat/chat.gguf", "org/embed/embed.gguf")]
