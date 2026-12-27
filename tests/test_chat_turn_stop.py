"""A stop ends its own chat turn, in each phase of the turn, and no other request."""

from __future__ import annotations

import contextlib
import time
from collections.abc import AsyncIterator, Callable
from typing import Any

import pytest

from lilbee.app.services import build_services, set_services
from lilbee.cli.tui.screens.chat import ChatScreen
from lilbee.core.config import cfg
from tests import _chat_turn_rig
from tests._chat_stop_rig import (
    ANSWER,
    BESIDE,
    CTX,
    NO_HISTORY,
    ON_THE_WIRE,
    ONE_SHOT,
    TURN,
    Beside,
    Phase,
    Rig,
    WatchedProvider,
    engine,
    openers_gone,
    question,
    use_chat_only,
)
from tests._chat_turn_rig import SURFACES, until

# A stop is polled ten times a second; the rest is room for a loaded host.
_PROMPT_S = 1.0
# A turn that outlives this ends only when the engine lets it go.
_WATCH_S = 5.0
_STOPPABLE = (
    Phase.ENGINE,
    Phase.COUNT,
    Phase.REFUSED,
    Phase.CRASHED,
    Phase.FIRST_WORD,
    Phase.TOKENS,
)
_CELLS = [
    pytest.param(surface, phase, id=f"{surface}-{phase.name}")
    for surface in SURFACES
    for phase in _STOPPABLE
    if not (phase is Phase.TOKENS and surface in ONE_SHOT)
    if not (phase is Phase.REFUSED and surface in NO_HISTORY)
]
# The terminal app counts the history itself, before it asks the provider.
_CELLS.append(pytest.param("tui", Phase.HISTORY, id="tui-HISTORY"))


@pytest.fixture
def turn_env(tmp_path, monkeypatch):
    """A chat-only library whose routes know the served model."""
    from lilbee.app import placement
    from lilbee.server import auth

    cfg.data_dir = tmp_path / "data"
    cfg.documents_dir = tmp_path / "documents"
    use_chat_only()
    monkeypatch.setattr(placement, "chat_engine_ready", lambda: True)
    monkeypatch.setattr("lilbee.mcp_server._ask_refusal", lambda: None)
    for module in (
        "chat_dispatch.dispatch",
        "chat_completions_api.routes",
        "anthropic_api.routes",
    ):
        monkeypatch.setattr(f"lilbee.server.{module}.preflight_chat_request", lambda _req: "m")
    monkeypatch.setattr("lilbee.server.handlers.rag._chat_warming_events", lambda: [])
    # The model of a request is the served one, so no request switches it.
    monkeypatch.setattr(WatchedProvider, "_switch_chat_model", lambda *_args: None)
    monkeypatch.setattr(WatchedProvider, "_chat_serves", lambda *_args: True)
    monkeypatch.setattr(auth.session_manager, "token", "t" * 43)
    yield
    set_services(None)


@contextlib.asynccontextmanager
async def _bench(surface: str, phase: Phase) -> AsyncIterator[tuple[Rig, WatchedProvider, Any]]:
    rig = Rig(phase)
    with engine(rig) as url:
        provider = WatchedProvider(rig, url)
        set_services(build_services(cfg, provider=provider))
        turn = SURFACES[surface]()
        try:
            async with turn.ready():
                yield rig, provider, turn
        finally:
            _let_go(rig, provider)


def _let_go(rig: Rig, provider: WatchedProvider) -> None:
    rig.stopped.set()
    rig.release.set()
    provider.engine_comes()


async def _watch_stop(
    rig: Rig, provider: WatchedProvider, turn: Any, stop: Callable[[], Any]
) -> tuple[bool, int]:
    """Stop the turn: whether its request ended in time, and its sends after the stop."""

    def over() -> bool:
        if rig.phase in ON_THE_WIRE and TURN not in rig.dropped:
            return False
        return turn.over() if rig.phase is Phase.HISTORY else TURN in rig.ended

    at = time.monotonic()
    await stop()
    # A refused turn is held before its second send until the stop had its time.
    in_time = await until(over, _PROMPT_S)
    _let_go(rig, provider)
    assert await until(over, _WATCH_S), "the turn never ended"
    assert await until(openers_gone, _WATCH_S), "a thread of the turn never ended"
    return in_time, rig.sends_after(TURN, at)


@pytest.mark.parametrize(("surface", "phase"), _CELLS)
async def test_a_stop_ends_its_own_turn_and_no_other(turn_env, surface: str, phase: Phase) -> None:
    async with _bench(surface, phase) as (rig, provider, turn):
        await turn.start(question(TURN, phase))
        assert await until(lambda: rig.is_parked(TURN), 20), "the turn never reached the phase"
        beside = Beside(provider)
        assert await until(lambda: rig.is_parked(BESIDE), 20), "no second request in the phase"
        in_time, sends = await _watch_stop(rig, provider, turn, turn.stop)
        other = await beside.ended()

    assert (in_time, sends, other) == (True, 0, ANSWER)
    assert rig.failures == [], "a stopped turn has no failure reason"


@pytest.mark.parametrize(
    ("surface", "step"),
    [
        ("tui", "trim"),
        ("tui", "condense"),
        ("tui", "prompt"),
        ("api-chat-stream", "prompt"),
        ("api-chat-stream", "condense"),
        ("api-chat", "prompt"),
    ],
)
async def test_a_stop_ends_each_count_of_a_long_history(
    turn_env, monkeypatch, surface: str, step: str
) -> None:
    """The engine sees the count end, and no chat request follows."""
    earlier = [
        {"role": "user", "content": question(TURN, Phase.HISTORY)},
        {"role": "assistant", "content": "By the window."},
    ]
    monkeypatch.setattr(_chat_turn_rig, "HISTORY", earlier * 4)
    cfg.chat_n_ctx_target = CTX
    cfg.chat_compaction = step == "condense"
    if step == "prompt":
        monkeypatch.setattr(ChatScreen, "_compact_history", lambda *_args: None)
    async with _bench(surface, Phase.HISTORY) as (rig, _provider, turn):
        await turn.start(question(TURN, Phase.NONE))
        assert await until(lambda: rig.is_parked(TURN), 20), "the history was never counted"
        await turn.stop()
        dropped = await until(lambda: TURN in rig.dropped, _PROMPT_S)

    assert (dropped, rig.calls) == (True, [])


@pytest.mark.parametrize("surface", SURFACES)
async def test_a_stop_just_before_the_request_starts_sends_nothing_late(
    turn_env, surface: str
) -> None:
    async with _bench(surface, Phase.FIRST_WORD) as (rig, provider, turn):
        beside = Beside(provider)
        assert await until(lambda: rig.is_parked(BESIDE), 20)
        await turn.start(question(TURN, Phase.FIRST_WORD))
        await turn.stop()
        # The stop can come before the provider is asked; then no call ever begins.
        await until(lambda: TURN in rig.ended, _PROMPT_S)
        held = TURN in rig.calls and not await until(lambda: TURN in rig.ended, _PROMPT_S)
        _let_go(rig, provider)
        other = await beside.ended()

    assert (held, other) == (False, ANSWER)


@pytest.mark.parametrize("surface", SURFACES)
async def test_a_stop_after_the_end_touches_no_other_request(turn_env, surface: str) -> None:
    async with _bench(surface, Phase.NONE) as (rig, provider, turn):
        await turn.start(question(TURN, Phase.NONE))
        assert "last" in await turn.answer()
        rig.phase = Phase.TOKENS
        beside = Beside(provider)
        assert await until(lambda: rig.is_parked(BESIDE), 20)
        await turn.stop()
        # A whole turn later, whatever the stop did has happened.
        rig.phase = Phase.NONE
        await turn.start(question(TURN, Phase.NONE))
        assert "last" in await turn.answer()
        _let_go(rig, provider)
        other = await beside.ended()

    assert other == ANSWER


@pytest.mark.parametrize("surface", SURFACES)
async def test_a_double_stop_is_one_stop(turn_env, surface: str) -> None:
    phase = Phase.FIRST_WORD if surface in ONE_SHOT else Phase.TOKENS
    async with _bench(surface, phase) as (rig, provider, turn):
        await turn.start(question(TURN, phase))
        assert await until(lambda: rig.is_parked(TURN), 20)
        beside = Beside(provider)
        assert await until(lambda: rig.is_parked(BESIDE), 20)

        async def twice() -> None:
            await turn.stop()
            await turn.stop()

        in_time, sends = await _watch_stop(rig, provider, turn, twice)
        other = await beside.ended()

    assert (in_time, sends, other) == (True, 0, ANSWER)


@pytest.mark.parametrize("surface", [s for s in SURFACES if s not in ONE_SHOT])
async def test_the_turns_after_a_stop_are_answered(turn_env, surface: str) -> None:
    async with _bench(surface, Phase.TOKENS) as (rig, provider, turn):
        for _ in range(5):
            rig.next_turn(Phase.TOKENS)
            await turn.start(question(TURN, Phase.TOKENS))
            assert await until(lambda: rig.is_parked(TURN), 20)
            await turn.stop()
            _let_go(rig, provider)
            with contextlib.suppress(OSError):
                await turn.answer()
            rig.phase = Phase.NONE
            await turn.start(question(TURN, Phase.NONE))
            assert "last" in await turn.answer()


async def test_stopping_one_of_two_turns_leaves_the_other_waiting_send(turn_env) -> None:
    """Twelve requests that wait after a crash outlive the stop of a turn beside them."""
    async with _bench("tui", Phase.CRASHED) as (rig, provider, turn):
        await turn.start(question(TURN, Phase.CRASHED))
        assert await until(lambda: rig.is_parked(TURN), 20)
        others = [Beside(provider) for _ in range(12)]
        assert await until(lambda: sum(w == BESIDE for w, _ in rig.sends) >= 12, 20)
        await turn.stop()
        assert await until(turn.over, _WATCH_S)
        _let_go(rig, provider)
        outcomes = [await other.ended() for other in others]

    assert outcomes == [ANSWER] * 12
